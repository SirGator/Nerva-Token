"""Replay all copy training targets from a frozen checkpoint, with only gold prefixes."""
import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path

import dialog_teacher as teacher
import dialog_year_copy as years


def replay(checkpoint,binary,device):
    costs,rows=teacher.score(binary,checkpoint,device,
        (("intact",case.prompt,case.year) for case in years.examples("mixed")))
    return dict(costs=costs,rows=rows,sha256=years.jobs.digest(checkpoint),
                engine_sha256=years.jobs.digest(binary),device=device)


def report(ref,run):
    if (run["sha256"]!=ref["sha256"] or run["engine_sha256"]!=ref["engine_sha256"] or
            min(run["costs"][k] for k in ("elapsed_s","cpu_s","peak_rss_kib"))<=0 or
            ref["training"]["metadata"]["training_sha256"]!=years.HASHES["mixed"]):
        raise ValueError("unmatched checkpoint or training corpus")
    seen={}
    for c,r in zip(years.panel(),ref["records"],strict=True):
        if c.group=="seen":
            seen[c.prompt]=r["prompt_tokens"],years.grade(c,r)["exact"]
    all_scores=[]
    wins=Counter()
    agreement=Counter()
    for c,(length,entries) in zip(years.examples("mixed"),run["rows"],strict=True):
        if (length<1 or [x[0] for x in entries]!=[*(2+ord(x) for x in c.year),1] or
                len(entries)!=5):
            raise ValueError("wrong number or stop")
        for goal,winner,rank,loss,gap in entries:
            if (not math.isfinite(loss+gap) or not 0<=gap<=loss+1e-5 or loss<0
                    or not 0<=winner<304 or not 1<=rank<=304
                    or (winner==goal and (rank!=1 or gap!=0))
                    or (gap>0)!=(rank>1)):
                raise ValueError("inconsistent prediction")
        all_scores.extend(entries)
        correct=all(x[0]==x[1] for x in entries)
        wins[c.frame]+=correct
        if c.prompt in seen:
            n,free=seen.pop(c.prompt)
            if n!=length:
                raise ValueError("unmatched question length")
            agreement[int(correct)==free]+=1
    if seen or sum(agreement.values())!=880:
        raise ValueError("unmatched overlap")
    summary=teacher.summary(all_scores)
    print("model,device,loss,top,total,all five,by frame,agreement on seen,seconds,KiB")
    print(run["sha256"][:12],run["device"],summary["loss"],summary["correct"],summary["n"],
          sum(wins.values()),*(wins[key] for key in years.TRAIN),agreement[True],
          run["costs"]["elapsed_s"],run["costs"]["peak_rss_kib"])
    return summary,wins,agreement


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("reference",type=Path)
    cli.add_argument("archive",type=Path)
    cli.add_argument("--binary",type=Path,default=Path("target/release/examples/neural_dialog"))
    cli.add_argument("--checkpoint",type=Path)
    cli.add_argument("--device",type=int)
    args=cli.parse_args()
    base=read(args.reference)
    if not args.checkpoint:
        report(base,read(args.archive))
        return
    if args.archive.exists():
        cli.error("new archive path required")
    result=replay(args.checkpoint,args.binary,args.device)
    report(base,result)
    data=json.dumps(result,separators=(",",":")).encode()
    with args.archive.open("xb") as f:
        f.write(gzip.compress(data,mtime=0))


if __name__=="__main__":
    main()
