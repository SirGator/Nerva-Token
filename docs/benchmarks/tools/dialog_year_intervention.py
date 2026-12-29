"""Factor the effects of three fitted slow-cell changes in an otherwise fixed graph."""
import argparse
from collections import Counter
import concurrent.futures
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
import time

import dialog_year_copy as y
from dialog_year_final import read,teacher

FIELDS=("slow_retention","slow_input","slow_coupling")
MASKS=tuple("".join(k) for k in itertools.product("01",repeat=3))


def cases():
    return [*y.examples("mixed"),*(c for c in y.panel() if c.group=="unseen")]


def fingerprint():
    text="".join(f"{r.key}\t{r.prompt}\t{r.year}\n" for r in cases())
    return hashlib.sha256(text.encode()).hexdigest()


def values(row):
    return y.check_slow(tuple(float(row[k]) for k in FIELDS))


def blend(mask,final,earlier):
    if mask not in MASKS:
        raise ValueError("unexpected factor combination")
    return [b if take=="1" else a for take,a,b in zip(mask,final,earlier,strict=True)]


def target_tokens(case):
    return [*(2+ord(x) for x in case.year),1]


def compact(c,record):
    n,items=record
    if n<=0 or [r[0] for r in items]!=target_tokens(c):
        raise ValueError("unexpected tokenizer for the copy task")
    winners=[e[1] for e in items]
    return [n,*winners,math.fsum(e[3] for e in items)]


def summary(data,ref=None):
    results={}
    for i,(case,(n,*row)) in enumerate(zip(cases(),data,strict=True)):
        if (len(row)!=6 or not isinstance(n,int) or n<1 or
                not all(isinstance(z,int) and 0<=z<304 for z in row[:-1]) or
                not math.isfinite(row[-1]) or row[-1]<0):
            raise ValueError("invalid year observation")
        target=target_tokens(case)
        complete=row[:-1]==target
        old=complete
        if ref is not None:
            if ref[i][0]!=n:
                raise ValueError("mismatched prompt length")
            old=ref[i][1:-1]==target
        g=case.frame if case.group=="unseen" else "train"
        results.setdefault(g,Counter()).update(total=1,exact=complete,loss=row[-1],
            gained=complete and not old,lost=old and not complete,correct=sum(
                a==b for a,b in zip(row[:-1],target,strict=True)))
    return results


def check_baseline(run,original,data):
    if run["sha256"]!=original["sha256"]:
        raise ValueError("wrong endpoint")
    # Independent CPU teacher replay on every training example.
    a=[compact(c,r) for c,r in zip(y.examples("mixed"),original["rows"],strict=True)]
    if a!=data[:len(a)]:
        raise ValueError("baseline changed on training data")
    # The five greedy choices agree with free GPU generation on held years.
    b=[y.grade(c,r)["exact"] for c,r in zip(y.panel(),run["records"],strict=True) if c.group=="unseen"]
    for row,c,free in zip(data[len(a):],cases()[len(a):],b,strict=True):
        if (row[1:-1]==[*(2+ord(x) for x in c.year),1])!=free:
            raise ValueError("free generation and branch disagree")


def report(model,reference,raw,early):
    if (model["sha256"]!=raw["sha256"] or raw["panel"]!=fingerprint()
            or set(raw["runs"])!=set(MASKS) or raw["elapsed_s"]<=0):
        raise ValueError("model, panel, cost or factor count mismatch")
    initial=raw["runs"]["000"]["records"]
    check_baseline(model,reference,initial)
    final=values(model["training"]["curve"][-1])
    print("seconds",raw["elapsed_s"],"switch from",final,"to",early)
    print("RGC train_NLL correct_steps all_five gained lost",*y.PROMPTS,"CPU_s wall_s KiB")
    out={}
    for mask in MASKS:
        run=raw["runs"][mask]
        costs=run["costs"]
        if (run["slow"]!=blend(mask,final,early)
                or min(costs[k] for k in ("elapsed_s","cpu_s","peak_rss_kib"))<=0):
            raise ValueError("unexpected intervention or cost")
        scores=summary(run["records"],initial)
        r=scores["train"]
        print(mask,round(r["loss"]/5/r["total"],7),r["correct"],r["exact"],r["gained"],r["lost"],
              *(scores[k]["exact"] for k in y.PROMPTS),
              *(costs[k] for k in ("cpu_s","elapsed_s","peak_rss_kib")))
        out[mask]=scores
    return out


def measure(binary,path,model,early,jobs):
    if y.jobs.digest(path)!=model["sha256"] or jobs<1:
        raise ValueError("wrong model or job count")
    inputs=cases()
    final=values(model["training"]["curve"][-1])
    def probe(mask):
        slow=blend(mask,final,early)
        costs,rows=teacher.score(binary,path,None,(("intact",c.prompt,c.year) for c in inputs),slow=slow)
        return mask,dict(costs=costs,slow=slow,
            records=[compact(c,r) for c,r in zip(inputs,rows,strict=True)])
    start=time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        runs=dict(pool.map(probe,MASKS))
    return dict(sha256=model["sha256"],engine=y.jobs.digest(binary),workers=jobs,
                panel=fingerprint(),elapsed_s=round(time.monotonic()-start,6),runs=runs)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("baseline",type=Path)
    cli.add_argument("teacher",type=Path)
    cli.add_argument("archive",type=Path)
    cli.add_argument("--tail",type=Path)
    cli.add_argument("--jobs",type=int,default=4)
    cli.add_argument("--binary",type=Path,default=Path("target/release/examples/neural_dialog"))
    cli.add_argument("--checkpoint",type=Path)
    args=cli.parse_args()
    base=read(args.baseline)
    ref=read(args.teacher)
    early=values(base["training"]["curve"][-2])
    if args.tail:
        tail=read(args.tail)
        if (tail["meta"]["sha256"]!=base["sha256"] or
                values(tail["updates"][-1])!=values(base["training"]["curve"][-1])):
            raise ValueError("tail mismatch")
        early=values(tail["updates"][-2])
    if not args.checkpoint:
        report(base,ref,read(args.archive),early)
        return
    if args.archive.exists():
        cli.error("new archive path required")
    result=measure(args.binary,args.checkpoint,base,early,args.jobs)
    report(base,ref,result,early)
    data=json.dumps(result,separators=(",",":")).encode()
    with args.archive.open("xb") as f:
        f.write(gzip.compress(data,mtime=0))


if __name__=="__main__":
    main()
