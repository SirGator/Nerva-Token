"""Direct-input loss gradients and actual interventions on balanced numeral reversals."""
import argparse
import gzip
import json
import math
from pathlib import Path
from statistics import median
import subprocess
import tempfile
import time

import german_year_swap as sw


def requests(directory, out):
    cases=list(sw.examples(sw.years.inventory(directory)["dev"]))
    if sw.fingerprint(cases)!=sw.PANEL:
        raise ValueError("unexpected question hashes")
    for i,(case,a,b) in enumerate(cases):
        alt=cases[i^1][0].prompt
        print(*(s.encode().hex() for s in (case.prompt,alt,a,b)),sep="\t",file=out)


def measure(args,reference):
    sha=sw.engines.digest(args.checkpoint)
    if sha!=reference["sha256"]:
        raise ValueError("wrong checkpoint for intervention archive")
    with tempfile.TemporaryFile(mode="w+t") as src,tempfile.TemporaryFile(mode="w+t") as dst:
        requests(args.data,src)
        src.seek(0)
        started=time.monotonic()
        with subprocess.Popen([args.binary,"gradient",args.checkpoint],stdin=src,stdout=dst) as child:
            meta=sw.engines.finish(child,started)
        meta.update(sha256=sha,engine_sha256=sw.engines.digest(args.binary),panel=sw.PANEL,model=reference["model"])
        dst.seek(0)
        return summarize(meta,dst,reference)


def parse(line,reference,a,b):
    prompt,prefix,target,nll,*fields=line.split("\t")
    p,loss=int(prompt),float(nll)
    x,y,z=reference["scores"]["intact"][2:]
    if (p!=reference["length"] or int(prefix)!=2 or len(fields)!=p+2 or
            int(target)!=ord(a[2])+2 or not math.isclose(loss,z-x,abs_tol=2e-5)):
        raise ValueError("loss or prefix does not reproduce the unperturbed decision")
    changed=[]
    maxima=[0.]*5
    ids=[]
    for i,field in enumerate(fields):
        u,v,*pieces=field.split(",")
        u,v=int(u),int(v)
        h,s,slow,amp,d=g=list(map(float,pieces))
        if (min(u,v,h,s,slow)<0 or not all(map(math.isfinite,g)) or
                (i==p+1 and (s!=0 or slow!=0)) or (u==v and d!=0)):
            raise ValueError("invalid state or current derivative")
        ids.append((u,v))
        if u!=v:
            changed.append([p+1-i,*g])
        maxima=[max(old,abs(new)) for old,new in zip(maxima,g)]
    if not changed or len(changed)%2 or ids[-3:]!=[(0,0),(51,51),(59,59)]:
        raise ValueError("missing swapped digits, answer event or shared 19")
    code=lambda y:[ord(d)+2 for d in y]
    pair=list(zip(code(a),code(b)))
    for i,j in zip(changed[::2],changed[1::2],strict=True):
        end=p+2-j[0]
        if i[0]!=j[0]+1 or j[0]<3 or ids[end-4:end]!=pair:
            raise ValueError("unexpected changed ports")
    return ids,dict(key=reference["key"],length=p,nll=loss,peak=maxima,changes=changed)


def summarize(meta,lines,reference):
    rows=[]
    for i,(line,r) in enumerate(zip(lines,reference["rows"],strict=True)):
        a,b=list(sw.calendar())[i//8]
        if i%2:
            a,b=b,a
        ids,record=parse(line,r,a,b)
        if i%2:
            if reversed_pair!=ids:
                raise ValueError("directions use different tokenizations")
        else:
            reversed_pair=[(v,u) for u,v in ids]
        rows.append(record)
    return dict(meta,rows=rows)


def secant(pair):
    # The log-normalization terms cancel exactly when both directions are averaged.
    return sum(row["scores"]["intact"][2]-row["scores"]["intact"][3] for row in pair)/2


def check(run,reference):
    if (run["panel"]!=sw.PANEL or reference["panel"]!=sw.PANEL or
            run["model"]!=reference["model"] or run["sha256"]!=reference["sha256"] or
            min(run[k] for k in ("elapsed_s","cpu_s","peak_rss_kib"))<=0):
        raise ValueError("unexpected model or missing costs")
    sw.aggregate(reference["rows"])
    for row,r in zip(run["rows"],reference["rows"],strict=True):
        _,_,x,_,z=r["scores"]["intact"]
        m=row["peak"]
        if (row["key"]!=r["key"] or row["length"]!=r["length"] or
                not math.isclose(row["nll"],z-x,abs_tol=2e-5) or
                len(m)!=5 or not all(math.isfinite(v) and v>=0 for v in m)):
            raise ValueError("unexpected example or nonfinite peak")
        changes=row["changes"]
        if (len(changes)<2 or len(changes)%2 or
                any(r[0]!=s[0]+1 for r,s in zip(changes[::2],changes[1::2]))):
            raise ValueError("expected adjacent pairs of digits")
        last=row["length"]
        for age,*g in changes:
            if not (3<=age<last and min(g[:3])>=0 and all(abs(x)<=v for x,v in zip(g,m,strict=True))):
                raise ValueError("invalid change")
            last=age


def report(run,reference):
    check(run,reference)
    print(run["model"],run["sha256"][:12],"s, KiB",run["elapsed_s"],run["peak_rss_kib"])
    print("frame lag peaks H S max/H amp contrast |local| |swap| positive local/swap same_sign/eligible peak>f32")
    for j,f in enumerate(sw.FRAMES):
        idx=[i for i in range(0,360,2) if i//2%4==j]
        rows=[run["rows"][k] for i in idx for k in (i,i+1)]
        local=[sum(c[-1] for row in rows[i:i+2] for c in row["changes"])/2 for i in range(0,len(rows),2)]
        exact=[secant(reference["rows"][i:i+2]) for i in idx]
        signs=[a*b>0 for a,b in zip(local,exact,strict=True) if min(abs(a),abs(b))>1e-4]
        values=[median(r["changes"][-1][0] for r in rows),
                median(r["peak"][0] for r in rows),median(r["peak"][1] for r in rows),
                max(r["peak"][0] for r in rows),
                median(abs(r["changes"][-1][-2]) for r in rows),median(abs(r["changes"][-1][-1]) for r in rows),
                median(map(abs,local)),median(map(abs,exact))]
        print(f,*[f"{v:.5g}" for v in values],sum(x>1e-4 for x in local),sum(x>1e-4 for x in exact),
              sum(signs),len(signs),sum(max(r["peak"][:3])>3.402823466e38 for r in rows))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path)
    cli.add_argument("reference",type=Path)
    cli.add_argument("--binary",type=Path,default=Path("target/release/examples/neural_dialog"))
    cli.add_argument("--data",type=Path)
    cli.add_argument("--checkpoint",type=Path)
    args=cli.parse_args()
    reference=json.loads(gzip.decompress(args.reference.read_bytes()))
    if args.checkpoint:
        if not args.data or args.archive.exists():
            cli.error("need data and fresh archive")
        run=measure(args,reference)
        report(run,reference)
        with args.archive.open("xb") as f:
            f.write(gzip.compress(json.dumps(run,sort_keys=True,separators=(",",":")).encode(),mtime=0))
    else:
        report(json.loads(gzip.decompress(args.archive.read_bytes())),reference)


if __name__=="__main__":
    main()
