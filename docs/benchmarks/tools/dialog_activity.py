"""Audit pre-question currents and synaptic trace sizes on a frozen direct graph."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile
import time

from assistant_run import digest,finish
from dialog_history import TEXT

RULES={"trained":None,"lower":[0.065,-0.5,12,9,8],"sensitive":[0.65,-0.5,12,-6,-12],
       "dry":[0,-0.5,12,9,8]}
FIELDS="tokens ticks writes clipped edges nonzero capped mass absolute signed cells high energy".split()


def panel():
    for source,text in TEXT.items():
        for n in (0,1,16,64,256,1024):
            yield source,n,f"{n}\t{text.encode().hex()}\n"


def record(args):
    payload="".join(row[2] for row in panel())
    data=dict(input=hashlib.sha256(payload.encode()).hexdigest(),model=digest(args.model),
              engine=digest(args.binary),period=args.period,results={})
    for name in (["trained"] if args.trained else RULES):
        rule=RULES[name]
        cmd=[args.binary,"activity",args.model]
        if rule is not None:
            cmd+=["--writes",*map(str,rule)]
        with tempfile.TemporaryFile("w+t") as src,tempfile.TemporaryFile("w+t") as dst:
            src.write(payload)
            src.seek(0)
            started=time.monotonic()
            with subprocess.Popen(cmd,stdin=src,stdout=dst) as child:
                result=finish(child,started)
            dst.seek(0)
            rows=[]
            for (source,_,_),line in zip(panel(),dst,strict=True):
                values=dict(zip(FIELDS,map(json.loads,line.strip().split("\t")),strict=True))
                rows.append(dict(values,source=source))
            data["results"][name]=dict(result,override=rule,rows=rows)
    summarize(data)
    with args.out.open("x") as f:
        print(json.dumps(data,indent=2,sort_keys=True),file=f)


def summarize(data):
    payload="".join(row[2] for row in panel())
    if data["input"]!=hashlib.sha256(payload.encode()).hexdigest() or "trained" not in data["results"]:
        raise ValueError("unexpected inputs")
    fixed=None
    for name,run in data["results"].items():
        if run["override"]!=RULES[name]:
            raise ValueError("unexpected control")
        print(name,run["elapsed_s"],run["peak_rss_kib"])
        print("text length writes clipping_fraction capped active abs signed rms")
        for (src,n,_),r in zip(panel(),run["rows"],strict=True):
            if (r["source"]!=src or r["tokens"]!=n or r["ticks"]!=data["period"]*n
                    or not all(math.isfinite(r[f]) for f in FIELDS)
                    or not (0<=r["capped"]<=r["nonzero"]<=r["edges"] and r["edges"]>0
                    and 0<=r["high"]<=r["cells"] and 0<=r["energy"]<=r["cells"] and r["cells"]>0
                    and 0<=r["clipped"]<=r["writes"]
                    and abs(r["signed"])<=r["absolute"]<=0.900001*r["mass"] and r["mass"]>0)):
                raise ValueError("invalid state diagnostic")
            size=(r["edges"],r["cells"],r["mass"])
            if fixed and fixed!=size:
                raise ValueError("graph changed during inference")
            fixed=size
            if (name=="dry" or n==0) and (r["writes"] or r["absolute"]):
                raise ValueError("nonzero write from empty control")
            print(src,n,r["writes"],round(r["clipped"]/max(1,r["writes"]),6),r["capped"],r["nonzero"],
                  round(r["absolute"]/r["mass"],6),round(r["signed"]/r["mass"],6),
                  round(math.sqrt(r["energy"]/r["cells"]),6))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("--model",type=Path)
    cli.add_argument("--binary",type=Path,default=Path("target/release/examples/neural_dialog"))
    cli.add_argument("--period",type=int,default=3)
    cli.add_argument("--trained",action="store_true",help="skip all overrides")
    args=cli.parse_args()
    if args.model is None:
        summarize(json.loads(args.out.read_text()))
    elif args.out.exists():
        cli.error("use a new path")
    else:
        record(args)
