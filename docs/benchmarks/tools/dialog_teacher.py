"""Position-wise diagnostics on a frozen dialogue graph. No answer counts as free generation."""
from collections import Counter
import math
import subprocess
import tempfile
import time

import assistant_run as engines


def score(binary,model,device,trials,signals=False,*,slow=None):
    """For each mode/question/answer, only correct preceding tokens may affect prediction."""
    command=[binary]+([] if device is None else ["--device",str(device)])+["teacher",model]
    if slow is not None:
        if len(slow)!=3 or not all(math.isfinite(x) for x in slow) or not 0<=slow[0]<=1:
            raise ValueError("invalid slow-state intervention")
        command+=["--diagnose-slow",*map(str,slow)]
    if signals:
        command.append("--signals")
    trials=list(trials)
    with tempfile.TemporaryFile("w+t") as src,tempfile.TemporaryFile("w+t") as dst:
        for mode,question,answer in trials:
            if mode not in ("intact","traces","cells","empty"):
                raise ValueError("unknown intervention")
            print(mode,question.encode().hex(),answer.encode().hex(),sep="\t",file=src)
        src.seek(0)
        started=time.monotonic()
        with subprocess.Popen(command,stdin=src,stdout=dst) as child:
            costs=engines.finish(child,started)
        dst.seek(0)
        return costs,[parse(line,signals) for _,line in zip(trials,dst,strict=True)]


def parse(line,signals=False):
    n,*items=line.rstrip("\n").split("\t")
    rows=[]
    for item in items:
        target,top,rank,loss,gap,*extra=item.split(",")
        x=tuple(map(float,extra))
        if (len(x)!=(2 if signals else 0) or not all(-1<=a<=1 for a in x)
                or signals and x[0]>x[1]):
            raise ValueError("invalid output cell activity")
        target,top,rank=int(target),int(top),int(rank)
        loss,gap=float(loss),float(gap)
        if (min(target,top)<0 or rank<1 or not math.isfinite(loss+gap)
                or min(loss,gap)<0 or gap>loss+1e-5 or (target==top and (rank!=1 or gap!=0))
                or (gap>0 and rank==1) or (gap==0 and rank>1)):
            raise ValueError("invalid teacher prediction")
        rows.append((target,top,rank,loss,gap,*x))
    if int(n)<1 or not rows or rows[-1][0]!=1 or any(r[0]<=1 for r in rows[:-1]):
        raise ValueError("invalid prefix length, target or end event")
    return int(n),rows


def summary(rows):
    n=len(rows)
    tops=Counter(r[1] for r in rows)
    top,count=tops.most_common(1)[0]
    signals={}
    if len(rows[0])==7:
        signals=dict(target_mean=math.fsum(r[5] for r in rows)/n,
                     winner_mean=math.fsum(r[6] for r in rows)/n,
                     target_high=sum(r[5]>=0.999 for r in rows),
                     winner_high=sum(r[6]>=0.999 for r in rows))
    return dict(**signals,n=n,correct=sum(r[0]==r[1] for r in rows),
                winner=top,frequency=count,distinct=len(tops),
                loss=math.fsum(r[3] for r in rows)/n,rank=math.fsum(r[2] for r in rows)/n,
                gap=math.fsum(r[4] for r in rows)/n)
