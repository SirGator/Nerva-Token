"""Verify layout identity and summarize stage timings from neural_dialog profile."""
import argparse
import csv
import math
from pathlib import Path
import re
from statistics import median


def summarize(rows):
    if not rows or len(rows)%16:
        raise ValueError("use complete sets of four rotations")
    shape=None
    keys={}
    times={(p,o):[] for o in (False,True) for p in (False,True)}
    for index,row in enumerate(rows):
        r,i=divmod(index,4)
        mode=(r+i)%4
        packed,local=bool(mode%2),bool(mode//2)
        key=row["sha256"]
        if ([row[x] for x in ("round","position","interleaved","oja")]!=
                [str(r),str(i),str(packed).lower(),str(local).lower()]
                or not re.fullmatch("[0-9a-f]{64}",key) or keys.setdefault(local,key)!=key):
            raise ValueError("preflight or rotation mismatch")
        dims=tuple(int(row[k]) for k in ("cells","edges","batch","periods","ticks"))
        if min(dims)<1 or dims[2] not in (8,16,32,64) or shape is not None and shape!=dims:
            raise ValueError("shape mismatch")
        shape=dims
        f,b=(float(row[k]) for k in ("forward_ms","backward_ms"))
        if not math.isfinite(f+b) or min(f,b)<=0:
            raise ValueError("invalid elapsed time")
        times[packed,local].append((f,b,f+b))
    return shape,{key:tuple(median(col) for col in zip(*seq,strict=True)) for key,seq in times.items()}


def report(path):
    with path.open() as f:
        rows=list(csv.DictReader(f,delimiter="\t"))
    shape,times=summarize(rows)
    print(path.name,"rounds cells edges batch periods ticks",len(rows)//4,*shape)
    print("interleave oja forward median, backward median, median of sums in ms")
    for mode,t in times.items():
        print(*mode,*(round(x,3) for x in t))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("files",type=Path,nargs="+")
    for path in cli.parse_args().files:
        report(path)
