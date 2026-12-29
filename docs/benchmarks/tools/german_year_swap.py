"""Vary only the order of the year digits. No semantic correctness claim about edited paragraphs."""
import argparse
from collections import Counter
import gzip
from itertools import combinations
import json
import math
from pathlib import Path
import statistics
import subprocess
import tempfile
import time

import assistant_run as engines
import dialog_contrast as probes
import dialog_year_copy as copy
import german_years as years


FRAMES=("end","question","reader","article")
CONFIGS=("intact","cells","traces","empty")
PANEL="8d34baa784f005ead070b84f1d056b568fc4d6bc27c6859b854c11b31294891c"


def calendar():
    # 45 contrasts, all ten digits equally frequent at both modified positions.
    for a,b in combinations("0123456789",2):
        yield ("19"+a+b,"19"+b+a)


def examples(dev):
    seen=set()
    pool=[]
    for row in dev:
        if row.context in seen or years.YEAR.search(row.question):
            continue
        seen.add(row.context)
        pool.append(row)
    for i,(r,pair) in enumerate(zip(pool[:45],calendar(),strict=True)):
        for frame in FRAMES:
            for j,date in enumerate(pair):
                key=f"swap-{i}-{frame}-{j}"
                if frame in copy.PROMPTS:
                    prompt=copy.PROMPTS[frame].format(date)
                else:
                    context=(f"Das Jahr war {date}." if frame=="reader"
                             else years.YEAR.sub(date,r.context))
                    prompt=years.Item(key,context,r.question,date).case().prompt
                if set(years.YEAR.findall(prompt))!={date}:
                    raise ValueError(f"{key} must have one unique four-digit candidate")
                yield years.data.Case(key,prompt,16),date,pair[1-j]


def fingerprint(trials):
    return years.data.sha("".join(f"{r.key} {years.data.sha(r.prompt)} {a} {b}\n"
                                    for r,a,b in trials))


def diagnostic(args,trials):
    with tempfile.TemporaryFile(mode="w+t") as src,tempfile.TemporaryFile(mode="w+t") as dst:
        for c,a,b in trials:
            for mode in CONFIGS:
                print(mode,*(s.encode().hex() for s in (c.prompt,a,b)),sep="\t",file=src)
        src.seek(0)
        cmd=[args.binary]
        if args.device is not None:
            cmd+=["--device",str(args.device)]
        started=time.monotonic()
        with subprocess.Popen(cmd+["probe",args.checkpoint],stdin=src,stdout=dst) as child:
            costs=engines.finish(child,started)
        dst.seek(0)
        responses=probes.parse(dst)
    if len(responses)!=len(trials)*len(CONFIGS):
        raise ValueError("unmatched probes")
    return costs,responses


def record(args):
    examples_in=list(examples(years.inventory(args.data)["dev"]))
    if fingerprint(examples_in)!=PANEL:
        raise ValueError("altered development questions")
    result=engines.direct(args,[c for c,_,_ in examples_in])
    costs,diagnostics=diagnostic(args,examples_in)
    readings=iter(diagnostics)
    rows=[]
    for (c,a,b),raw in zip(examples_in,result.pop("records"),strict=True):
        if raw["key"]!=c.key or raw["prompt"]!=c.prompt:
            raise ValueError("mismatched free response")
        row=dict(key=c.key,prompt=years.data.sha(c.prompt),length=raw["prompt_tokens"],
                 output=raw["text"],tokens=raw["tokens"],finish=raw["stop"],scores={})
        for mode in CONFIGS:
            ids,shared,t,foil,top,rank,x,y,logz=next(readings)
            if (len(ids)+1!=row["length"] or shared!=[ord(d)+2 for d in "19"] or
                    (t,foil)!=(ord(a[2])+2,ord(b[2])+2)):
                raise ValueError("expected identical 19 prefix followed by swapped digits")
            row["scores"][mode]=[top,rank,x,y,logz]
        rows.append(row)
    return dict(result,rows=rows,probe=costs,panel=PANEL)


def aggregate(rows):
    if len(rows)!=360:
        raise ValueError("expected 90 distinct years in four frames")
    results={k:Counter() for k in FRAMES}
    scores={(k,m):[] for k in FRAMES for m in CONFIGS}
    sig=[]
    records=iter(rows)
    for i,pair in enumerate(calendar()):
        for frame in FRAMES:
            ra,rb=next(records),next(records)
            stats=results[frame]
            for j,r in enumerate((ra,rb)):
                if (r["key"]!=f"swap-{i}-{frame}-{j}" or r["finish"] not in ("stop","length","invalid")
                        or not 1<=r["tokens"]<=16 or r["length"]<5 or set(r["scores"])!=set(CONFIGS)):
                    raise ValueError("unexpected response")
                sig.append(f'{r["key"]} {r["prompt"]} {pair[j]} {pair[1-j]}\n')
            if ra["length"]!=rb["length"]:
                raise ValueError("token length varied between conditions")
            outputs=[r["output"].strip() if r["finish"]=="stop" else "" for r in (ra,rb)]
            stats["changed"]+=(ra["output"],ra["finish"])!=(rb["output"],rb["finish"])
            stats["stop"]+=sum(r["finish"]=="stop" for r in (ra,rb))
            stats["valid"]+=sum(bool(years.YEAR.fullmatch(s)) for s in outputs)
            stats["exact"]+=sum(v==a for v,a in zip(outputs,pair,strict=True))
            stats["both"]+=tuple(outputs)==pair
            # Exploratory error analysis. One right response can come from
            # repeating the same member of a pair in both assignments.
            stats["foil"]+=sum(v==a for v,a in zip(outputs,pair[::-1],strict=True))
            stats["fixed_member"]+=outputs[0]==outputs[1] and outputs[0] in pair
            for mode in CONFIGS:
                sa,sb=ra["scores"][mode],rb["scores"][mode]
                if not all(1<=r[1] and r[0]>=0 and all(map(math.isfinite,r[2:])) and
                           r[4]+1e-5>=max(r[2],r[3]) for r in (sa,sb)):
                    raise ValueError("invalid logit or rank")
                margins=[r[2]-r[3] for r in (sa,sb)]
                both=all(r[0]==ord(a[2])+2 for r,a in zip((sa,sb),pair,strict=True))
                change=sum(margins)/2
                if mode=="empty" and (sa[0]!=sb[0] or change!=0):
                    raise ValueError("a reset retained prefix information")
                scores[frame,mode].append((change,min(margins)>0,both))
    if years.data.sha("".join(sig))!=PANEL:
        raise ValueError("unknown pairing")
    return results,scores


def report(result):
    if (result["panel"]!=PANEL or min(v[k] for v in (result,result["probe"])
              for k in ("elapsed_s","peak_rss_kib"))<=0):
        raise ValueError("missing panel or cost")
    results,scores=aggregate(result["rows"])
    print(result["model"],result["sha256"][:12],"s,KiB",*(v[k] for v in (result,result["probe"])
            for k in ("elapsed_s","peak_rss_kib")))
    print("frame stops valid exact both changed foil fixed_member")
    for frame,stats in results.items():
        print(frame,*(stats[k] for k in ("stop","valid","exact","both","changed","foil","fixed_member")))
        for mode in CONFIGS:
            values=scores[frame,mode]
            delta,preferred,both=zip(*values,strict=True)
            print("  ",mode,"positive negative preferred top median",
                  sum(v>1e-4 for v in delta),sum(v< -1e-4 for v in delta),
                  sum(preferred),sum(both),round(statistics.median(delta),6))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path)
    cli.add_argument("--data",type=Path)
    cli.add_argument("--checkpoint",type=Path)
    cli.add_argument("--label")
    cli.add_argument("--device",type=int)
    cli.add_argument("--binary",type=Path,default=Path("target/release/examples/neural_dialog"))
    cli.set_defaults(plain=False)
    args=cli.parse_args()
    if args.checkpoint:
        if not args.data or not args.label or args.archive.exists():
            cli.error("need --data, --label and a fresh path")
        result=record(args)
        report(result)
        with args.archive.open("xb") as f:
            f.write(gzip.compress(json.dumps(result,sort_keys=True,separators=(",",":")).encode(),mtime=0))
    else:
        report(json.loads(gzip.decompress(args.archive.read_bytes())))


if __name__=="__main__":
    main()
