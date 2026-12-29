"""Training-only input labels and the false multiplication rate on unlabelled Python tasks."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import dialog_coverage as coverage
import dialog_instruction_case as case
import dialog_labels as task
import dialog_wording_runs as w

p=w.p
PORTS="159e3c4720cd73f0c660e637e4f0b2b876c0ce922bdfe49a901377ffca8477ba"
PANEL="7f54ac836e5868fef96c347168ad81a0481a242e129762be665965e62fd20093"
HASHES={
    "tied":"860f6db3b9241e1b5a08ace0e97c90a2f098cd0bbc7915db8982fd7383c9a48e",
    "uniform":"4d44db5dde67f008d1bb9452577d59859b02329bca86243b54b6c9ed3603e0b2",
    "balanced":"6dbdd70b96ce752af85975bc2125582fc7922c5d626c3b1cf46a81f398422cb6",
}


def prompts():
    return [*w.prompts(),*task.ins.cases(),*list(case.prompts())[::3]]


def inventory(binary,src,variant):
    rows=list(task.samples(variant))
    ports,enc=coverage.read(binary,src,256,[x.prompt for x in rows]+list(case.SPELLINGS[:2]))
    tally={k:Counter() for k in ("M","Q")}
    for row in rows:
        counts=Counter(enc[row.prompt])
        for char in tally:
            tally[char][row.op]+=counts[2+ord(char)]
    for op in p.OPS:
        n=task.count_m(variant,op)
        if tally["M"][op]!=n+112*(op=="*") or tally["Q"][op]!=784-n:
            raise ValueError("unexpected label allocation")
    if len(ports)!=514 or any(enc[s]!=[2+x for x in s.encode()] for s in case.SPELLINGS[:2]):
        raise ValueError("case sensitive segmentation changed")
    contents="".join(f"{r.prompt}\t{r.answer}\t{r.text.hex()}\n" for r in ports)
    return p.sha(contents)


def score(result):
    tests=prompts()
    if (result["panel"]!=PANEL or p.fingerprint(tests)!=PANEL or len(result["records"])!=len(tests)):
        raise ValueError("unexpected evaluation panel")
    if "labels" in result:
        run=result["labels"]
        text=task.corpus(run["variant"])
        w.verify_text(result,run,text,HASHES,w.recipe(run["seed"]))
        c=run["curve"][-1]
        if (int(c["transitions"])!=342944*24 or int(c["targets"])!=51072*24
                or run["ports"]!=PORTS):
            raise ValueError("unmatched update totals or vocabulary")
    rows=result["records"]
    w.score(dict(result,panel=[w.base.ALL,w.PANEL],records=rows[:1536]))
    ins=task.ins.report(dict(result,panel=task.ins.PANEL,records=rows[1536:1856]))
    return ins,contrast(tests[1536:],rows[1536:])


def contrast(tests,rows):
    data={"Markdown":Counter(),"markdown":Counter()}
    a=rows[1:320:2]
    b=rows[320:]
    for i,(before,after) in enumerate(zip(a,b,strict=True)):
        for term,q,r in zip(data,(tests[2*i+1],tests[i+320]),(before,after),strict=True):
            if term not in q.prompt or before["prompt_tokens"]!=after["prompt_tokens"]:
                raise ValueError("unexpected spelling or character lengths")
            score=p.grade(q,r)
            tally=data[term]
            tally+=score
            if score["parsed"] and p.parts(r["text"])[1]=="*":
                tally["true_star" if q.op=="*" else "false_star"]+=1
            if score["parsed"]:
                tally["chosen_"+p.parts(r["text"])[1]]+=1
            tally["same"]+=before["ids"]==after["ids"]
    fields="total parsed correct name op number true_star false_star same".split()
    print("spelling",*fields)
    for k,tally in data.items():
        print(k,*(tally[key] for key in fields))
        print("operators", k, {op:tally["chosen_"+op] for op in p.OPS})
    return data


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path)
    opt=cli.add_mutually_exclusive_group()
    opt.add_argument("--train",type=Path)
    opt.add_argument("--checkpoint",type=Path)
    cli.add_argument("--variant",choices=task.VARIANTS)
    cli.add_argument("--seed",type=int,default=16463)
    cli.add_argument("--label")
    cli.add_argument("--device",type=int)
    cli.add_argument("--binary",type=Path,default=Path("target/release/examples/neural_dialog"))
    cli.set_defaults(plain=False)
    args=cli.parse_args()
    if not args.train and not args.checkpoint:
        score(json.loads(gzip.decompress(args.archive.read_bytes())))
        return
    if args.archive.exists():
        cli.error("new archive path required")
    if args.train:
        if not args.variant or args.device is None:
            cli.error("training requires a variant and device")
        args.label=f"{args.variant}-{args.seed}"
        args.checkpoint,details=w.fit_text(args,task.corpus(args.variant),HASHES,w.recipe(args.seed))
        details["ports"]=inventory(args.binary,args.train/"train.tsv",args.variant)
    elif not args.label:
        cli.error("name the comparison checkpoint")
    tasks=prompts()
    result=w.engines.direct(args,tasks)
    result["panel"]=p.fingerprint(tasks)
    if args.train:
        result["labels"]=details
    score(result)
    with args.archive.open("xb") as f:
        f.write(gzip.compress(json.dumps(result,ensure_ascii=False,separators=(",",":")).encode(),mtime=0))


if __name__=="__main__":
    main()
