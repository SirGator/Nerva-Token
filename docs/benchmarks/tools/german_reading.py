"""Internal 72-paragraph GermanQuAD check. Never expose the reference spans to a model."""
import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import statistics

import assistant_run as engines

REV = "16aa458eef26a021a3ad072f0acce63b129d355a"
DIGEST = {"train":"5437eadc64c069d514cf7bc0121d4d66241fb49273884aa3812c0ef054947f2f",
          "test":"d7b276bc806bc95fe0cffca2339bfee232e28fe44716534b8612945d3d336a2b"}
BINS = [(0,1000),(1000,2000),(2000,3200)]
PANEL = "05f285bf6f363e9d265bfe5f4dc81f5c1be61690b4c13fef74471c018b98c842"


def sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def source(root, split):
    import duckdb
    path = root / (split+".parquet")
    if engines.digest(path)!=DIGEST[split]:
        raise ValueError(f"{split} checksum mismatch")
    with duckdb.connect(":memory:",config={"threads":2}) as con:
        records=con.read_parquet(str(path)).project("id, context, question, answers").fetchall()
    if len(records)!={"train":11518,"test":2204}[split] or len({r[0] for r in records})!=len(records):
        raise ValueError("unexpected record count or duplicate ID")
    for identifier,context,q,labels in records:
        if not context or not q or not labels["text"]:
            raise ValueError(f"empty record {identifier}")
        for offset,span in zip(labels["answer_start"],labels["text"],strict=True):
            if offset<0 or not span or context[offset:offset+len(span)]!=span:
                raise ValueError(f"invalid reference span {identifier}")
    return records


def prompt(context,question):
    return ("Antworte nur mit der genauen Textstelle aus dem Absatz, ohne Erklärung.\n\n"
            +context+"\n\nFrage: "+question+"\nAntwort:")


@dataclass(frozen=True)
class Case:
    key: str
    prompt: str
    limit: int = 96


def select(rows):
    # The sort uses only public record IDs. Remove repeated paragraphs and
    # questions. Never sort or filter by the number or content of annotations.
    items=sorted(rows,key=lambda r:sha("NERVA-gqa-1/"+str(r[0])))
    paragraphs,questions=set(),set()
    for lo,hi in BINS:
        count=0
        for i,c,q,_ in items:
            if c in paragraphs or q in questions or not lo<len(c.encode())<=hi:
                continue
            paragraphs.add(c)
            questions.add(q)
            yield hi,i,c,q
            count+=1
            if count==24:
                break
        if count!=24:
            raise ValueError("a length stratum is incomplete")


def inventory(root):
    test=source(root,"test")
    train=source(root,"train")
    for index in (1,2):
        if not {r[index] for r in train}.isdisjoint(r[index] for r in test):
            raise ValueError("training and evaluation text overlap")
    labels={i:record["text"] for i,_,_,record in test}
    cases=[]
    metadata={}
    for hi,i,c,q in select(test):
        case=Case(f"gqa-{i}",prompt(c,q))
        cases.append(case)
        metadata[case.key]=(hi,len(c.encode()),labels[i])
    if sha("".join(sha(c.prompt) for c in cases))!=PANEL:
        raise ValueError("the reading panel has changed")
    return cases,metadata


def tokens(s):
    return Counter(re.findall(r"\w+",s.casefold()))


def word_f1(answer,reference):
    a,b=tokens(answer),tokens(reference)
    d=a.total()+b.total()
    return 2*(a & b).total()/d if d else float(answer.strip()==reference.strip())


def grade(row,case,meta):
    if (row["key"],row["prompt"])!=(case.key,case.prompt):
        raise ValueError("mismatched evaluation record")
    if (row["stop"] not in ("stop","length","invalid")
            or type(row["tokens"]) is not int or not 1<=row["tokens"]<=case.limit
            or type(row["prompt_tokens"]) is not int or row["prompt_tokens"]<1
            or row["stop"]=="length" and row["tokens"]!=case.limit):
        raise ValueError("unsupported or malformed trajectory")
    hi,size,labels=meta
    answer=row["text"].strip()
    valid=row["stop"]!="invalid"
    exact=valid and any(answer==label.strip() for label in labels)
    f1=max(word_f1(answer,l) for l in labels) if valid else 0.
    return dict(key=case.key,band=hi,context_bytes=size,prompt_sha256=sha(case.prompt),
                output_sha256=sha(row["text"]),stop=row["stop"],prompt_tokens=row["prompt_tokens"],
                tokens=row["tokens"],exact=exact,f1=f1)


def evaluate(raw,root):
    cases,meta=inventory(root)
    rows=[grade(r,c,meta[c.key]) for r,c in zip(raw["records"],cases,strict=True)]
    return dict({k:v for k,v in raw.items() if k!="records"},source_revision=REV,rows=rows)


def report(results):
    rows=results["rows"]
    if (len(rows)!=72 or len(set(r["key"] for r in rows))!=72 or results["source_revision"]!=REV
            or sha("".join(r["prompt_sha256"] for r in rows))!=PANEL):
        raise ValueError("unexpected evaluation panel")
    print(results["model"],"seconds",results["elapsed_s"],"RSS KiB",results["peak_rss_kib"])
    for hi in [v for _,v in BINS]+[None]:
        group=[r for r in rows if hi is None or r["band"]==hi]
        if len(group)!=(24 if hi else 72):
            raise ValueError("missing records")
        print(hi or "all","exact",sum(r["exact"] for r in group),"/",len(group),
              "F1",round(statistics.mean(r["f1"] for r in group),6),
              "stops",dict(Counter(r["stop"] for r in group)),
              "prompt",sum(r["prompt_tokens"] for r in group),
              "generated",sum(r["tokens"] for r in group))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data",type=Path)
    cli.add_argument("out",type=Path,help="new metric file, excludes paragraphs and answers")
    cli.add_argument("private",type=Path,help="full records, outside the repositories")
    sub=cli.add_subparsers(dest="engine",required=True)
    ref=sub.add_parser("reference")
    ref.add_argument("root",type=Path)
    ref.add_argument("--port",type=int,default=18973)
    direct=sub.add_parser("direct")
    direct.add_argument("label")
    direct.add_argument("checkpoint",type=Path)
    direct.add_argument("--binary",type=Path,default=Path("target/release/examples/neural_dialog"))
    direct.add_argument("--device",type=int)
    direct.set_defaults(plain=False)
    sub.add_parser("replay")
    args=cli.parse_args()
    if args.engine=="replay":
        raw=json.loads(args.private.read_text())
        result=evaluate(raw,args.data)
        if result!=json.loads(args.out.read_text()):
            raise ValueError("stored metrics differ from the private answers")
    else:
        if args.out.exists() or args.private.exists():
            cli.error("use fresh paths")
        cases,_=inventory(args.data)
        engine=engines.reference if args.engine=="reference" else engines.direct
        raw=engine(args,cases)
        with args.private.open("x",encoding="utf-8") as fd:
            print(json.dumps(raw,ensure_ascii=False),file=fd)
        result=evaluate(raw,args.data)
        with args.out.open("x",encoding="utf-8") as fd:
            print(json.dumps(result,sort_keys=True,indent=2),file=fd)
    report(result)


if __name__=="__main__":
    main()
