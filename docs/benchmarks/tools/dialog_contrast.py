"""Paired teacher-forced probes. None of these scores count as generated answers."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import time
import os

from dialog_practice import NAMES, SYMBOLS, inventory
from dialog_train import digest

MODES = ("intact","cells","traces","empty")


def pairs():
    lookup = {q:(s,a) for _,s,q,a in inventory()}
    def pair(group,split,q,p):
        s,a = lookup[q]
        t,b = lookup[p]
        if s!=split or t!=split or q==p or a==b:
            raise ValueError(f"{group} has an invalid contrast")
        return (group,split,q,p,a,b)

    for split in ("train","language"):
        def question(i,n):
            if split=="train":
                return f"Als JSON mit name und nr: {NAMES[i]}, {n}"
            return f"Name {NAMES[i]}, Nummer {n}. Bitte JSON mit name und nr."
        # The same rows appear in both forms. Remove both members of
        # any pair for which either item would use the held combination.
        for i in range(0,len(NAMES),2):
            for n in range(10):
                if n not in {(i+4)%10,(i+5)%10}:
                    yield pair("name",split,question(i,n),question(i+1,n))
        for i in range(len(NAMES)):
            for n in range(0,10,2):
                if (i+4)%10 not in {n,n+1}:
                    yield pair("number",split,question(i,n),question(i,n+1))
    for i,x in enumerate(SYMBOLS):
        n = 1+i%9
        yield pair("operator","pair",f"Python-Ausdruck für {x} plus {n}",
                   f"Python-Ausdruck für {x} mal {n}")
        yield pair("operator","language",f"Schreibe {x} plus {n} als Python-Ausdruck.",
                   f"Schreibe {x} mal {n} als Python-Ausdruck.")
    for i,a in enumerate(NAMES):
        b=NAMES[i^1]
        yield pair("change","pair",f"Früher {a}. Jetzt {b}. Wer war es vorher?",
                   f"Früher {a}. Jetzt {b}. Wer ist es aktuell?")
        yield pair("change","language",f"Erst {a}, dann {b}. Wer hatte vorher Dienst?",
                   f"Erst {a}, dann {b}. Wer hat jetzt Dienst?")


def requests():
    for k,(group,split,q,p,a,b) in enumerate(pairs()):
        for mode in MODES:
            for prompt,expected,foil in [(q,a,b),(p,b,a)]:
                yield k, group, split, mode, prompt, expected, foil


def ids(s):
    return [int(i) for i in s.split(",")] if s else []


def parse(lines):
    scores=[]
    for line in lines:
        prompt,shared,target,foil,top,rank,x,y,z=line.split("\t")
        scores.append([ids(prompt),ids(shared),int(target),int(foil),int(top),int(rank),
                       float(x),float(y),float(z)])
    return scores


def record(output,checkpoint,binary,device):
    if output.exists():
        raise FileExistsError(output)
    payload = "".join(mode+"\t"+"\t".join(s.encode().hex() for s in (q,a,b))+"\n"
                      for _,_,_,mode,q,a,b in requests())
    cmd = [binary]+([] if device is None else ["--device",str(device)])+["probe",checkpoint]
    import tempfile
    with tempfile.TemporaryFile(mode="w+") as fd, tempfile.TemporaryFile(mode="w+") as src:
        src.write(payload)
        src.seek(0)
        start=time.monotonic()
        with subprocess.Popen(cmd,stdin=src,stdout=fd) as proc:
            _,status,usage=os.wait4(proc.pid,0)
            proc.returncode=os.waitstatus_to_exitcode(status)
            if proc.returncode:
                raise subprocess.CalledProcessError(proc.returncode,cmd)
        elapsed=time.monotonic()-start
        fd.seek(0)
        data = dict(model=digest(checkpoint),engine=digest(binary),device=device,
                    elapsed_s=round(elapsed,6),peak_rss_kib=usage.ru_maxrss,
                    cpu_s=round(usage.ru_utime+usage.ru_stime,6),rows=parse(fd))
    summarize(data)
    with output.open("xb") as f:
        f.write(gzip.compress(json.dumps(data,separators=(",",":")).encode(),mtime=0))


def summarize(data):
    rows=data["rows"]
    tasks=list(requests())
    encoded=json.dumps(tasks,ensure_ascii=False,separators=(",",":")).encode()
    if hashlib.sha256(encoded).hexdigest()!="5896ac50b50b10503412236a51f814cd1eda09876c1d6211a9b98d3181824f4e":
        raise ValueError("the ordered prompt/target pairs changed")
    if len(rows)!=len(tasks):
        raise ValueError("unexpected number of contrasts")
    collect={}
    for i in range(0,len(rows),2):
        k,group,split,mode,*_=tasks[i]
        a,b=rows[i:i+2]
        if a[1]!=b[1] or a[2]!=b[3] or b[2]!=a[3] or a[0]==b[0]:
            raise ValueError("contrasts do not share the answer prefix or swap candidates")
        for j,r in enumerate((a,b)):
            if (r[:4]!=rows[2*len(MODES)*k+j][:4] or r[2]==r[3] or
                    r[5]<1 or min(r[2:5])<0 or (r[2]==r[4] and r[5]!=1) or
                    (r[5]==1 and r[6]<r[7]) or not all(math.isfinite(v) for v in r[6:]) or
                    r[8]+1e-6<max(r[6:8])):
                raise ValueError("invalid branch observation")
        if mode=="empty" and (a[4]!=b[4] or a[6]!=b[7] or a[7]!=b[6] or a[8]!=b[8]):
            raise ValueError("the empty control retained prompt information")
        values=collect.setdefault((group,split,mode),[])
        # A change in signed preference is a change in log odds.
        values.append([(a[6]-a[7])+(b[6]-b[7]), int(a[6]>a[7] and b[6]>b[7]),
                       int(a[2]==a[4] and b[2]==b[4]), (a[8]-a[6]+b[8]-b[6])/2,
                       sum(int(row[2] in row[0]) for row in (a,b)),
                       sum(int(row[2]==row[4]) for row in (a,b))])
    print("model",data["model"],"seconds",data["elapsed_s"],"RSS KiB",data["peak_rss_kib"])
    print("group split mode pairs positive median_delta both_preferred both_top NLL token_in_prompt top")
    for key,vals in collect.items():
        delta,both,exact,nll,seen,top=zip(*vals)
        print(*key,len(delta),sum(d>0 for d in delta),round(statistics.median(delta),4),
              sum(both),sum(exact),round(statistics.mean(nll),5),sum(seen),sum(top))
    return collect


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path)
    cli.add_argument("--model",type=Path)
    cli.add_argument("--binary",type=Path,default=Path("target/release/examples/neural_dialog"))
    cli.add_argument("--device",type=int)
    args=cli.parse_args()
    if args.model:
        record(args.archive,args.model,args.binary,args.device)
    else:
        summarize(json.loads(gzip.decompress(args.archive.read_bytes())))
