"""Case-only changes to two misleading byte ports in the instruction."""
import argparse
from collections import Counter
from dataclasses import replace
import gzip
import json
from pathlib import Path

import assistant_run as engines
import dialog_coverage as coverage
import dialog_instruction_order as order
import dialog_instructions as c
import dialog_programs as p
import dialog_wording as task
import dialog_wording_runs as w

SPELLINGS=("Markdown","markdown","MArkdown","mArkdown")


def prompts():
    for item in c.cases()[1::2]:
        if item.prompt.count(SPELLINGS[0])!=1:
            raise ValueError("ambiguous letter change")
        for spelling in SPELLINGS[1:]:
            yield replace(item,key=item.key+'-'+spelling,prompt=item.prompt.replace(SPELLINGS[0],spelling))


def check_ports(binary,train):
    if engines.digest(train)!=w.HASHES["crossed"]:
        raise ValueError("need original crossed training data")
    training=list(task.samples("crossed"))
    questions=[*c.cases()[1::2],*prompts()]
    ports,enc=coverage.read(binary,train,256,[x.prompt for x in training+questions])
    for original in questions[:160]:
        a=enc[original.prompt]
        for spelling,changes in zip(SPELLINGS[1:],[[(77,109)],[(97,65)],[(77,109),(97,65)]],strict=True):
            b=enc[original.prompt.replace(SPELLINGS[0],spelling)]
            if [(x-2,y-2) for x,y in zip(a,b,strict=True) if x!=y]!=changes:
                raise ValueError("compound token changed")
    print("port occurrences",*p.OPS)
    for char in "MmaA":
        index=ord(char)+2
        counts=Counter()
        for case in training:
            counts[case.op]+=enc[case.prompt].count(index)
        if sum(counts.values())!=ports[index].prompt:
            raise ValueError("inconsistent port counts")
        print(char,ports[index].prompt,*(counts[op] for op in p.OPS))


def report(base,run):
    cases=list(prompts())
    if (base["sha256"]!=c.CANDIDATE or run["sha256"]!=c.CANDIDATE
            or base["engine_sha256"]!=run["engine_sha256"] or base["panel"]!=c.PANEL
            or run["panel"]!=p.fingerprint(cases) or base["options"]!=run["options"]
            or run["options"]!=["batch"] or min(run["elapsed_s"],run["peak_rss_kib"])<=0
            or len(base["records"])!=320 or len(run["records"])!=480):
        raise ValueError("mismatched evaluation")
    counts={s:Counter() for s in SPELLINGS}
    fields="total parsed correct name op number yes_star false_star unchanged invalid length".split()
    for i,c0 in enumerate(c.cases()[1::2]):
        first=base["records"][2*i+1]
        rows=[first,*run["records"][3*i:3*i+3]]
        for k,t,r in zip(SPELLINGS,[c0,*cases[3*i:3*i+3]],rows,strict=True):
            if r["prompt_tokens"]!=first["prompt_tokens"] or r["prompt_tokens"]<=0:
                raise ValueError("changed input length")
            grade=p.grade(t,r)
            z=counts[k]
            z+=grade
            if grade["parsed"]:
                op=p.parts(r["text"])[1]
                z[op]+=1
                if op=="*":
                    z["yes_star" if t.op=="*" else "false_star"]+=1
            z["unchanged"]+=first["ids"]==r["ids"]
    print("extra s,KiB",run["elapsed_s"],run["peak_rss_kib"])
    print("spelling",*fields,*p.OPS)
    for k,data in counts.items():
        print(k,*(data[field] for field in fields),*(data[op] for op in p.OPS))
    return counts


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("baseline",type=Path)
    cli.add_argument("archive",type=Path)
    cli.add_argument("--binary",type=Path,default=Path("target/release/examples/neural_dialog"))
    cli.add_argument("--checkpoint",type=Path)
    cli.add_argument("--check-ports",type=Path)
    cli.set_defaults(plain=False,device=None,label="case-e18")
    args=cli.parse_args()
    base=order.read(args.baseline)
    if args.check_ports:
        check_ports(args.binary,args.check_ports)
    if not args.checkpoint:
        report(base,order.read(args.archive))
        return
    if args.archive.exists():
        cli.error("new archive path required")
    result=engines.direct(args,list(prompts()))
    result["panel"]=p.fingerprint(prompts())
    report(base,result)
    data=json.dumps(result,ensure_ascii=False,separators=(",",":")).encode()
    with args.archive.open("xb") as f:
        f.write(gzip.compress(data,mtime=0))


if __name__=="__main__":
    main()
