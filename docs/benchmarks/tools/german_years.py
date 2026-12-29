"""Read the year from an entire GermanQuAD paragraph. No retrieval or extraction at inference."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
import re

import assistant_run as engines
import dialog_practice as practice
import german_reading as data

YEAR = re.compile(r"(?<!\d)(?:1\d|20)\d\d(?!\d)")
COUNTS = {"train":(421,316,73), "dev":(104,79,20), "test":(95,70,18)}

SIGNATURES = {
    "train":"132560ff4263e6492828a25c70b16b0ee02978a30622922fd45d35b634a90687",
    "dev":"c1e0d74bfbe5b6c198cdfb2fed2691943f0f589a6717c626942e7d744c5d8647",
    "test":"21a25b46b062301dac7c3aa65c184ece20ab0b9b7dd4f275e1bde961c8e77d05",
}


@dataclass(frozen=True)
class Item:
    key: str
    context: str
    question: str
    year: str

    def case(self):
        return data.Case(self.key,
            "Bitte antworte nur mit einer vierstelligen Jahreszahl.\n\n"
            + self.context + "\n\nFrage: " + self.question + "\nAntwort:", 16)

    def candidates(self):
        return YEAR.findall(self.context)


def select(records, excluded):
    for identifier,c,q,a in records:
        if c in excluded:
            continue
        years={s.strip() for s in a["text"] if YEAR.fullmatch(s.strip())}
        if not years:
            continue
        if len(years)!=1:
            raise ValueError(f"multiple years in reference for {identifier}")
        y,=years
        if y not in YEAR.findall(c) or y in q:
            raise ValueError(f"invalid year question {identifier}")
        yield Item(f"year-{identifier}",c,q,y)


def inventory(root):
    train=data.source(root,"train")
    test=data.source(root,"test")
    excluded={r[2] for r in data.select(test)}
    if len(excluded)!=72 or data.sha("".join(
        data.sha(data.prompt(c,q)) for _,_,c,q in data.select(test)))!=data.PANEL:
        raise ValueError("the reserved reading panel changed")
    available=list(select(train,set()))
    dev=set(sorted({r.context for r in available},key=lambda c:data.sha("NERVA-years-1/"+c))[:79])
    # One question occurs in different paragraphs on both sides. Retain the dev copy.
    held={r.question for r in available if r.context in dev}
    parts={"train":[r for r in available if r.context not in dev and r.question not in held],
           "dev":[r for r in available if r.context in dev],
           "test":list(select(test,excluded))}
    contexts,questions=set(),set()
    for split,rows in parts.items():
        rows.sort(key=lambda r:data.sha("NERVA-years-1/"+r.key))
        by_text=defaultdict(set)
        for r in rows:
            by_text[r.context].add(r.year)
        if (len(rows),len(by_text),sum(len(s)>1 for s in by_text.values()))!=COUNTS[split]:
            raise ValueError(f"unexpected {split} split")
        if not contexts.isdisjoint(by_text) or not questions.isdisjoint(r.question for r in rows):
            raise ValueError("overlapping input across splits")
        if signature(rows)!=SIGNATURES[split]:
            raise ValueError(f"{split} data changed")
        contexts.update(by_text)
        questions.update(r.question for r in rows)
    return parts


def signature(rows):
    return data.sha("".join(r.key+"\t"+data.sha(r.case().prompt)+"\t"+data.sha(r.year)+"\n" for r in rows))


def training_text(rows):
    return "".join(practice.escape(r.case().prompt)+"\t"+r.year+"\n" for r in rows)


def majority(train):
    counts=Counter(r.year for r in train)
    return min(counts,key=lambda y:(-counts[y],y))



def grade(item, row, most):
    case=item.case()
    if (case.key!=row["key"] or case.prompt!=row["prompt"] or row["prompt_tokens"]<1 or
            not 1<=row["tokens"]<=case.limit or row["stop"] not in ("stop","length","invalid")):
        raise ValueError("wrong prompt or invalid output")
    ans=row["text"].strip()
    candidates=item.candidates()
    valid=row["stop"]=="stop" and bool(YEAR.fullmatch(ans))
    return dict(key=item.key, context=data.sha(item.context), size=len(item.context.encode()),
                prompt=data.sha(case.prompt), target=data.sha(item.year), output=data.sha(row["text"]),
                stop=row["stop"], prompt_tokens=row["prompt_tokens"], tokens=row["tokens"],
                valid=valid, mentioned=valid and ans in candidates, exact=valid and item.year==ans,
                unique=len(set(candidates)), first=candidates[0]==item.year, last=candidates[-1]==item.year,
                most=most==item.year)


def evaluate(parts, split, result):
    train=parts["train"]
    most=majority(train)
    rows=[grade(case,r,most) for case,r in zip(parts[split],result["records"],strict=True)]
    return dict({k:v for k,v in result.items() if k!="records"},source_revision=data.REV,
                split=split, rows=rows)


def reassigned(items, records):
    """Expected counts when reassigning the actual outputs uniformly to all prompts.

    Repeated mentions within one paragraph count once. Preserve all failed
    outputs in the denominator. This is a descriptive control, not a p-value.
    """
    if not items or len(items)!=len(records):
        raise ValueError("need equally sized lists of prompts and answers")
    guesses=Counter(r["text"].strip() for r in records if r["stop"]=="stop"
                    and YEAR.fullmatch(r["text"].strip()))
    n=len(items)
    return (len(guesses),
            sum(guesses[m] for item in items for m in set(item.candidates()))/n,
            sum(guesses[item.year] for item in items)/n)


def repetitions(strings):
    """Count repeated final digits in complete four-digit outputs, including out-of-range ones."""
    numbers=[s for s in strings if re.fullmatch(r"[0-9]{4}",s)]
    return len(numbers),sum(s[-1]==s[-2] for s in numbers),sum(s[-1]==s[-2]==s[-3] for s in numbers)


def contrasts(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[r["context"]].append(r)
    for group in groups.values():
        gold={r["target"] for r in group}
        if len(gold)>1:
            yield group


def stats(rows):
    return [len(rows),*(sum(r[k] for r in rows) for k in ("valid","mentioned","exact","first","last","most")),
            round(sum(1/r["unique"] for r in rows),2)]


def report(result):
    rows=result["rows"]
    split=result["split"]
    signature=data.sha("".join(f'{r["key"]}\t{r["prompt"]}\t{r["target"]}\n' for r in rows))
    groups=list(contrasts(rows))
    counts=len(rows),len({r["context"] for r in rows}),len(groups)
    if (result["source_revision"]!=data.REV or signature!=SIGNATURES[split]
            or COUNTS[split]!=counts or min(result["elapsed_s"],result["peak_rss_kib"])<=0):
        raise ValueError("unexpected data, panel or cost")
    if result["model"]==engines.GGUF and result["sha256"]!=engines.SHA:
        raise ValueError("reference checkpoint changed")
    for row in rows:
        if (row["stop"] not in ("stop","length","invalid") or not 1<=row["tokens"]<=16
                or min(row["prompt_tokens"],row["size"],row["unique"])<1
                or not all(type(row[k]) is bool for k in ("first","last","most","valid","mentioned","exact"))
                or not (row["exact"]<=row["mentioned"]<=row["valid"]<=(row["stop"]=="stop"))):
            raise ValueError("invalid year score")
    print(split,result["model"],"s",result["elapsed_s"],"RSS KiB",result["peak_rss_kib"],
          "input",sum(r["prompt_tokens"] for r in rows),"output",sum(r["tokens"] for r in rows),
          "finishes",dict(Counter(r["stop"] for r in rows)))
    print("subset n valid mentioned exact first last most uniform")
    for label,subset in [("all",rows),("one",[r for r in rows if r["unique"]==1]),
                         ("multiple",[r for r in rows if r["unique"]>1]),
                         ("contrasts",[r for group in groups for r in group])]:
        print(label,*stats(subset))
    print("same context, different labels:",len(groups),
          "different output",sum(len({r["output"] for r in g})>1 for g in groups),
          "multiple distinct correct",sum(len({r["target"] for r in g if r["exact"]})>1 for g in groups),
          "fully correct",sum(all(r["exact"] for r in g) for g in groups))


def save(path, result):
    report(result)
    with path.open("xb") as f:
        f.write(gzip.compress(json.dumps(result,sort_keys=True,separators=(",",":")).encode(),mtime=0))


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    sub=parser.add_subparsers(dest="action")
    ref=sub.add_parser("reference")
    ref.add_argument("root",type=Path)
    ref.add_argument("--port",default=18973,type=int)
    ref.set_defaults(context=24576)
    direct=sub.add_parser("direct")
    direct.add_argument("label")
    direct.add_argument("checkpoint",type=Path)
    direct.add_argument("--binary",type=Path,default=Path("target/release/examples/neural_dialog"))
    direct.add_argument("--device",type=int)
    direct.set_defaults(plain=False)
    for p in (ref,direct,sub.add_parser("replay")):
        p.add_argument("data",type=Path)
        p.add_argument("private",type=Path,help="private input and output file outside repository")
        p.add_argument("split",choices=COUNTS)
    args=parser.parse_args()
    if not args.action:
        report(read(args.archive))
        return
    parts=inventory(args.data)
    if args.action=="replay":
        raw=json.loads(args.private.read_text(encoding="utf-8"))
        scored=evaluate(parts,args.split,raw)
        if read(args.archive)!=scored:
            raise ValueError("private replay mismatch")
        report(scored)
        print("distinct valid; expected mentioned, exact after random reassignment",
              *reassigned(parts[args.split],raw["records"]))
        print("four digits, same last two, same last three for outputs and labels",
              repetitions(r["text"].strip() for r in raw["records"] if r["stop"]=="stop"),
              repetitions(item.year for item in parts[args.split]))
        return
    if args.archive.exists() or args.private.exists():
        parser.error("use fresh paths")
    engine=engines.reference if args.action=="reference" else engines.direct
    cases=[r.case() for r in parts[args.split]]
    raw=engine(args,cases)
    with args.private.open("x",encoding="utf-8") as f:
        json.dump(raw,f,ensure_ascii=False)
    save(args.archive,evaluate(parts,args.split,raw))


if __name__=="__main__":
    main()
