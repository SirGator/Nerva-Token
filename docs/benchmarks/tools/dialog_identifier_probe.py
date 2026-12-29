"""First-response decision when only the order of two input bytes changes."""
import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import tempfile
import time

import assistant_run as engines
import dialog_contrast as probe
import dialog_identifier_runs as cases
import dialog_teacher as teacher


def questions():
    for k,item in enumerate(cases.task.panel()):
        word=item.name
        before,after=re.split(r"\b"+word+r"\b",item.prompt)
        yield "original",item.prompt,word
        yield "last",before+after+word,word
        if k%16<2:
            yield "alone",word,word


def codes(s):
    return [b+2 for b in s.encode()]


def run(args):
    with tempfile.TemporaryFile("w+t") as src,tempfile.TemporaryFile("w+t") as dst:
        for _,q,name in questions():
            print("intact",q.encode().hex(),name.encode().hex(),name[::-1].encode().hex(),sep="\t",file=src)
        src.seek(0)
        start=time.monotonic()
        with subprocess.Popen([args.binary,"probe",args.checkpoint],stdin=src,stdout=dst) as process:
            stats=engines.finish(process,start)
        dst.seek(0)
        rows=probe.parse(dst)
    return dict(model=engines.digest(args.checkpoint),engine=engines.digest(args.binary),**stats,records=rows)


def report(model,data):
    if (model["sha256"]!=data["model"] or min(data["elapsed_s"],data["peak_rss_kib"])<=0
            or model["panel"][-1]!=cases.PANEL):
        raise ValueError("unmatched graph")
    pending={}
    values={}
    free=iter(model["records"][-512:])
    for (tag,q,name),r in zip(questions(),data["records"],strict=True):
        if (r[:4]!=[codes(q),[],*codes(name)] or not 0<=r[4]<258 or not 1<=r[5]<=258
                or min(r[8]-r[6],r[8]-r[7]) < -1e-5 or not all(math.isfinite(x) for x in r[6:])):
            raise ValueError("unmatched or invalid byte scores")
        if tag=="original":
            record=next(free)
            if q!=record["prompt"] or r[4]!=record["ids"][0]:
                raise ValueError("original winner differs from free GPU generation")
        if tag not in pending:
            pending[tag]=(q,name,r)
            continue
        old,token,a=pending.pop(tag)
        if name!=token[::-1] or Counter(old)!=Counter(q) or old==q:
            raise ValueError("invalid contrast")
        values.setdefault(tag,[]).append(((a[6]-a[7])+(r[6]-r[7]),
            int(a[6]>a[7] and r[6]>r[7]),int(a[4]==a[2] and r[4]==r[2]),
            int(a[4]==a[2])+int(r[4]==r[2]),int(a[4]==r[4])))
    if pending:
        raise ValueError("missing reversal")
    print("seconds, KiB",data["elapsed_s"],data["peak_rss_kib"])
    print("placement pairs positive zero median both_preferred both_win individual_first same_winner")
    for tag,v in values.items():
        d,pre,top,first,same=zip(*v)
        print(tag,len(d),sum(x>0 for x in d),d.count(0),statistics.median(d),
              sum(pre),sum(top),sum(first),sum(same))
    return values


def practice(variant):
    # The key remains unchanged when the two curricula exchange letters.
    return sorted(cases.task.samples(variant),key=lambda q:cases.p.sha("nerva-id-training/"+q.key))[:512]


def check_training(model,trial):
    qs=practice(model["identifiers"]["variant"])
    if (model["sha256"]!=trial["sha256"] or model["engine_sha256"]!=trial["engine_sha256"]
            or cases.p.fingerprint(qs)!=trial["fingerprint"] or
            min(trial["costs"][x] for x in ("peak_rss_kib","elapsed_s","cpu_s"))<=0):
        raise ValueError("unmatched diagnostic")
    rows=[]
    for q,(n,r) in zip(qs,trial["rows"],strict=True):
        if (n!=1+len(q.prompt.encode()) or [x[0] for x in r]!=codes(q.answer)+[1]
                or any(not 0<=b<258 or not 1<=rank<=258 or not math.isfinite(loss+gap)
                       or loss<0 or not 0<=gap<=loss+1e-5 for _,b,rank,loss,gap in r)):
            raise ValueError("wrong prefix, answer or scores")
        rows.append(r)
    print("sample",trial["costs"],teacher.summary([e for r in rows for e in r]),
          "complete",sum(all(a==b for a,b,*_ in r) for r in rows))
    print("initial",teacher.summary([r[0] for r in rows]))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("baseline",type=Path)
    cli.add_argument("archive",type=Path)
    cli.add_argument("--binary",type=Path,default=Path("target/release/examples/neural_dialog"))
    cli.add_argument("--checkpoint",type=Path)
    cli.add_argument("--training",type=Path)
    args=cli.parse_args()
    base=json.loads(gzip.decompress(args.baseline.read_bytes()))
    if args.training:
        if args.checkpoint:
            if args.training.exists() or args.archive.exists():
                cli.error("new archive paths required")
            qs=practice(base["identifiers"]["variant"])
            costs,rows=teacher.score(args.binary,args.checkpoint,None,(("intact",q.prompt,q.answer) for q in qs))
            trial=dict(costs=costs,rows=rows,sha256=engines.digest(args.checkpoint),
                       engine_sha256=engines.digest(args.binary),fingerprint=cases.p.fingerprint(qs))
            check_training(base,trial)
            with args.training.open("xb") as f:
                f.write(gzip.compress(json.dumps(trial,separators=(",",":")).encode(),mtime=0))
        else:
            check_training(base,json.loads(gzip.decompress(args.training.read_bytes())))
    if args.checkpoint:
        if args.archive.exists():
            cli.error("new archive path required")
        data=run(args)
        report(base,data)
        with args.archive.open("xb") as f:
            f.write(gzip.compress(json.dumps(data,separators=(",",":")).encode(),mtime=0))
    else:
        report(base,json.loads(gzip.decompress(args.archive.read_bytes())))


if __name__=="__main__":
    main()
