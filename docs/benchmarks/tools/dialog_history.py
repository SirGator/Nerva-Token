"""Does unrelated prior activity interfere with the next familiar question?"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time

from assistant_run import digest, finish
from dialog_practice import inventory

# Both end in a newline. At length 1 this is the only token.
# Repeating the text permits identical suffixes at all measured lengths.
TEXT={
    "fact": "Lina hat die Nummer 2.\n"*256,
    "prose": ("Als die Straßenbahn an der Endstation hielt, regnete es. "
              "Jemand hatte einen Stadtplan auf der Bank vergessen. "
              "Der Fahrer faltete ihn zusammen und schob ihn ins Seitenfach. "
              "Unter dem Dach warteten schon drei Kinder mit Fahrrädern. "
              "Im letzten Wagen ließ sich die Tür erst beim zweiten Versuch öffnen.\n")*32,
}
LIMIT=32


def panel():
    rows=inventory()
    for group,n in (("position",32),("word",48),("expression",48),("fact",32)):
        choices=sorted(((q,a) for g,s,q,a in rows if g==group and s=="pair"),
                       key=lambda x: hashlib.sha256(("NERVA-history/"+x[0]).encode()).digest())
        if len(choices)<n:
            raise ValueError("insufficient development examples")
        for q,a in choices[:n]:
            yield group,q,a


def plan():
    yield "fact",0,"intact"
    for name in TEXT:
        for length in (1,16,64,256,1024):
            yield name,length,"intact"
        for mode in ("dry","cells","traces","reset"):
            yield name,256,mode
    for length in (16,64,256,1024):
        yield "fact",length,"silent"


def input_text():
    queries=list(panel())
    for name,length,mode in plan():
        yield f"{mode}\t{TEXT[name].encode().hex()}\t{length}\t{len(queries)}\n"
        for _,q,_ in queries:
            yield f"{LIMIT}\t{q.encode().hex()}\n"


def parse(lines):
    queries=list(panel())
    groups=[]
    for name,length,mode in plan():
        n,ticks,count=map(int,next(lines).split("\t"))
        if length!=n or count!=len(queries):
            raise ValueError("unexpected history header")
        rows=[]
        for _ in queries:
            reason,prefix,total,raw,ids=next(lines).rstrip("\n").split("\t")
            ids=list(map(int,ids.split(",")))
            if int(total)!=len(ids):
                raise ValueError("unexpected trajectory length")
            rows.append([reason,int(prefix),raw,ids])
        groups.append(dict(source=name,length=n,mode=mode,ticks=ticks,rows=rows))
    if next(lines,None) is not None:
        raise ValueError("extra model output")
    return groups


def summarize(data):
    queries=list(panel())
    if data["input"]!=hashlib.sha256("".join(input_text()).encode()).hexdigest():
        raise ValueError("history panel changed")
    period=data["period"]
    if period<=0 or type(period) is not int:
        raise ValueError("invalid period")
    ref=data["trials"][0]["rows"]
    ref_hits=None
    summary={}
    print(data["model"][:12],data["elapsed_s"],"s",data["peak_rss_kib"],"KiB")
    print("history length mode exact lost rescued same empty length invalid unique by group")
    for key,test in zip(plan(),data["trials"],strict=True):
        name,n,mode=key
        if key!=(test["source"],test["length"],test["mode"]) or test["ticks"]!=(0 if mode=="reset" else period*n):
            raise ValueError("history, mode or clock mismatch")
        if mode=="reset" and test["rows"]!=ref:
            raise ValueError("reset failed to restore fresh responses")
        if name=="prose" and n==1 and test["rows"]!=data["trials"][1]["rows"]:
            raise ValueError("newline control mismatch")
        counts=Counter()
        hits=set()
        distinct=set()
        for i,(query,r,old) in enumerate(zip(queries,test["rows"],ref,strict=True)):
            group,_,target=query
            reason,prefix,raw,ids=r
            text=bytes.fromhex(raw)
            if (not 1<=len(ids)<=LIMIT or any(type(x) is not int or x<0 for x in ids)
                    or prefix<2 or prefix!=old[1] or reason not in ("stop","length","invalid")
                    or reason=="stop" and ids[-1]!=1 or min(ids[:-1],default=2)<2
                    or reason=="length" and (len(ids)!=LIMIT or ids[-1]<2)):
                raise ValueError("malformed history output")
            if reason!="invalid":
                text.decode("utf-8")
            if reason=="stop" and text==target.encode():
                counts[group]+=1
                hits.add(i)
            counts[reason]+=1
            counts["empty"]+=reason=="stop" and not text
            counts["same"]+=r==old
            distinct.add((reason,raw))
        if ref_hits is None:
            ref_hits=hits
        metrics=[len(hits),len(ref_hits-hits),len(hits-ref_hits),counts["same"],
                 counts["empty"],counts["length"],counts["invalid"],len(distinct)]
        metrics.extend(counts[k] for k in ("position","word","expression","fact"))
        summary[key]=metrics
        print(name,n,mode,*metrics)
    return summary


def record(args):
    payload="".join(input_text())
    cmd=[args.binary]+([] if args.device is None else ["--device",str(args.device)])+["history",args.model]
    data=dict(input=hashlib.sha256(payload.encode()).hexdigest(),model=digest(args.model),
              engine=digest(args.binary),period=args.period,device=args.device)
    if args.writes is not None:
        cmd+=["--writes",*map(str,args.writes)]
        data["write_override"]=args.writes
    with tempfile.TemporaryFile("w+t") as src,tempfile.TemporaryFile("w+t") as dst:
        src.write(payload)
        src.seek(0)
        started=time.monotonic()
        with subprocess.Popen(cmd,stdin=src,stdout=dst) as child:
            data.update(finish(child,started))
        dst.seek(0)
        data["trials"]=parse(iter(dst))
    summarize(data)
    with args.out.open("xb") as f:
        f.write(gzip.compress(json.dumps(data,separators=(",",":")).encode(),mtime=0))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("--binary",type=Path,default=Path("target/release/examples/neural_dialog"))
    cli.add_argument("--device",type=int)
    cli.add_argument("--period",type=int,default=3)
    cli.add_argument("--model",type=Path)
    cli.add_argument("--writes",type=float,nargs=5,help="diagnostic intervention over the whole run")
    args=cli.parse_args()
    if args.model is None:
        summarize(json.loads(gzip.decompress(args.out.read_bytes())))
    elif args.out.exists():
        cli.error("use a new path")
    else:
        record(args)
