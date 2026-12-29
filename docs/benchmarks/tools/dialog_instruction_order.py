"""Place a fixed instruction on either side of the operation. Compare unaltered utterances."""
import argparse
from collections import Counter
from dataclasses import replace
import gzip
import json
from pathlib import Path

import assistant_run as engines
import dialog_instructions as c
import dialog_programs as p

INTRO="Schreibe einen Python-Ausdruck."
EXTRA="Eine Zeile Python als Antwort genügt mir."
ORDER=("brief","clear","brief_first","clear_first","extra_last","extra_first")


def variants():
    cases=c.cases()
    for a,b in zip(cases[::2],cases[1::2],strict=True):
        brief,clear=c.HINTS["brief"],c.HINTS["clear"]
        body=a.prompt.removeprefix(INTRO+" ").removesuffix(" "+brief)
        if a.prompt!=f"{INTRO} {body} {brief}" or b.prompt!=f"{INTRO} {body} {clear}" or a.answer!=b.answer:
            raise ValueError("unmatched intent")
        yield a,b,*(replace(a,key=a.key[:-5]+label,prompt=f"{INTRO} {s}")
                    for label,s in zip(ORDER[2:],(f"{brief} {body}",f"{clear} {body}",
                        f"{body} {brief} {EXTRA}",f"{EXTRA} {body} {brief}"),strict=True))


def prompts():
    return [x for group in variants() for x in group[2:]]


def check_costs(records):
    a,b,u,v,x,y=[r["prompt_tokens"] for r in records]
    if a<1 or a!=u or not b==v==x==y==a+15:
        raise ValueError("instruction lengths or tokenisation changed")


def report(before,after):
    if (before["panel"]!=c.PANEL or after["panel"]!=p.fingerprint(prompts())
            or before["sha256"]!=c.CANDIDATE or after["sha256"]!=c.CANDIDATE
            or before["engine_sha256"]!=after["engine_sha256"]
            or before["options"]!=after["options"] or after["options"]!=["batch"]
            or min(after["elapsed_s"],after["peak_rss_kib"])<=0):
        raise ValueError("unmatched models or evaluation settings")
    a,b=before["records"],after["records"]
    if (len(a),len(b))!=(320,640):
        raise ValueError("wrong record count")
    totals={key:Counter() for key in ORDER}
    operations={key:Counter() for key in ORDER}
    for i,cases in enumerate(variants()):
        rows=a[2*i:2*i+2]+b[4*i:4*i+4]
        check_costs(rows)
        grades=[p.grade(t,r) for t,r in zip(cases,rows,strict=True)]
        for label,record,grade,ref in zip(ORDER,rows,grades,(0,1,0,1,1,4),strict=True):
            counts=totals[label]
            counts+=grade
            if grade["parsed"]:
                operations[label][p.parts(record["text"])[1]]+=1
            base=grades[ref]
            counts.update(prompt=record["prompt_tokens"],won=int(grade["correct"]>base["correct"]),
                lost=int(grade["correct"]<base["correct"]),
                both=grade["correct"]*base["correct"],same=record["ids"]==rows[ref]["ids"])
    print("extra s,KiB",after["elapsed_s"],after["peak_rss_kib"])
    fields="total prompt parsed name op number correct won lost both same length invalid".split()
    print("condition",*fields,*p.OPS)
    for k,data in totals.items():
        print(k,*(data[field] for field in fields),*(operations[k][op] for op in p.OPS))
    return totals


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("baseline",type=Path)
    cli.add_argument("archive",type=Path)
    cli.add_argument("--binary",type=Path,default=Path("target/release/examples/neural_dialog"))
    cli.add_argument("--checkpoint",type=Path)
    cli.set_defaults(plain=False,device=None,label="order-e18")
    args=cli.parse_args()
    base=read(args.baseline)
    if not args.checkpoint:
        report(base,read(args.archive))
        return
    if args.archive.exists():
        cli.error("new archive path required")
    result=engines.direct(args,prompts())
    result["panel"]=p.fingerprint(prompts())
    report(base,result)
    data=json.dumps(result,ensure_ascii=False,separators=(",",":")).encode()
    with args.archive.open("xb") as f:
        f.write(gzip.compress(data,mtime=0))


if __name__=="__main__":
    main()
