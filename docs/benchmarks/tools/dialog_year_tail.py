"""Reproduce the slow-cell endpoint and locate abrupt changes in its last 330 updates."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import statistics
from pathlib import Path

import dialog_year_intervention as exp

y=exp.y
COUNT=330
START=5280-COUNT


def path(directory,step):
    return directory/"tail"/f"step-{step:08}.nvt"


def fit(folder,binary,device,base):
    text=y.corpus("mixed")
    if hashlib.sha256(text.encode()).hexdigest()!=y.HASHES["mixed"]:
        raise ValueError("unexpected training rows")
    folder.mkdir(parents=True,exist_ok=False)
    (folder/"train.tsv").write_text(text,encoding="utf-8")
    settings=base["training"]["metadata"]["settings"]
    y.jobs.train(folder,settings,binary=binary,device=device,checkpoint_every=47,inspect_tail=COUNT)


def pack(folder):
    file,=folder.glob("*.meta")
    with file.with_suffix(".tsv").open() as f:
        curve=list(csv.DictReader(f,delimiter="\t"))
    with (folder/"tail"/"updates.tsv").open() as f:
        updates=list(csv.DictReader(f,delimiter="\t"))
    return dict(meta=json.loads(file.read_text()),curve=curve,updates=updates,
                checkpoints=[y.jobs.digest(path(folder,k)) for k in range(START,5281)])


def drift(p,q):
    r,a,b=p
    s,c,d=q
    if max(r,s)>=1:
        raise ValueError("the infinite fixed-current bound requires strict contraction")
    return (abs(s-r)*abs(a*b)/(1-r)+abs(c*d-a*b))/(1-s)


def report(base,raw):
    reference=base["training"]["metadata"]
    m=raw["meta"]
    curve=raw["curve"]
    if (any(m[key]!=reference[key] for key in ("training_sha256","sha256","settings","bytes"))
            or m["inspect_tail"]!=COUNT or len(raw["checkpoints"])!=COUNT+1
            or raw["checkpoints"][-1]!=base["sha256"]
            or raw["checkpoints"][-1]!=m["sha256"] or min(m["elapsed_s"],m["peak_rss_kib"])<=0):
        raise ValueError("endpoint, training schedule or observation span changed")
    for a,b in zip(base["training"]["curve"],curve,strict=True):
        if any(a[k]!=b[k] for k in a if k!="seconds"):
            raise ValueError("training trajectory changed")
    start=curve[-2]
    if int(start["update"])!=START:
        raise ValueError("unexpected observation start")
    previous=exp.values(start)
    losses=[]
    jumps=[]
    bounds=[]
    for step,row in zip(range(START+1,5281),raw["updates"],strict=True):
        loss=float(row["loss_before"])
        if (int(row["update"])!=step or int(row["targets"])!=160 or
                int(row["epoch"])!=(step-1)//110+1 or not math.isfinite(loss) or loss<0):
            raise ValueError("misaligned update")
        losses.append(loss)
        state=exp.values(row)
        delta=[a-b for a,b in zip(state,previous,strict=True)]
        jumps.append((max(map(abs,delta)),step,loss,*delta))
        bounds.append(drift(previous,state))
        previous=state
    mean=math.fsum(losses)/COUNT
    if (abs(mean-float(curve[-1]["train_nll"]))>1e-7 or previous!=exp.values(curve[-1])):
        raise ValueError("window endpoint or mean inconsistent")
    print("seconds KiB MiB",m["elapsed_s"],m["peak_rss_kib"],m["sampled_peak_mib"])
    print("NLL",mean,"first, last, worst batch",losses[0],losses[-1],max(losses))
    print("largest shared slow changes (magnitude,update,loss,delta R,G,C)")
    for jump in sorted(jumps,reverse=True)[:5]:
        print(*jump)
    print("drift, last, median, above .02",bounds[-1],statistics.median(bounds),sum(b>0.02 for b in bounds))
    print("before final",*exp.values(raw["updates"][-2]))
    print("last",*previous)
    return jumps


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("baseline",type=Path)
    cli.add_argument("archive",type=Path)
    opt=cli.add_mutually_exclusive_group()
    opt.add_argument("--train",type=Path)
    opt.add_argument("--collect",type=Path)
    cli.add_argument("--binary",type=Path,default=Path("target/release/examples/neural_dialog"))
    cli.add_argument("--device",type=int,default=0)
    args=cli.parse_args()
    base=exp.read(args.baseline)
    if not args.train and not args.collect:
        report(base,exp.read(args.archive))
        return
    if args.archive.exists():
        cli.error("new archive path required")
    if args.train:
        fit(args.train,args.binary,args.device,base)
    result=pack(args.train or args.collect)
    report(base,result)
    data=json.dumps(result,separators=(",",":")).encode()
    with args.archive.open("xb") as f:
        f.write(gzip.compress(data,mtime=0))


if __name__=="__main__":
    main()
