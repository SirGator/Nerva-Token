"""Copy unseen four-digit years with the same direct graph and stopping event as the paragraph task."""
import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import gzip
import json
import math
from pathlib import Path

import assistant_run as engines
import dialog_practice as practice
import dialog_program_runs as programs
import dialog_results as audit
import dialog_train as jobs
import german_years as years


# The first prompt ends with the number. The others increasingly separate
# the last target digit in the input from the first digit in the response.
PROMPTS = {
    "end":"Gib nur das Jahr aus: {}",
    "period":"Nenne die Jahreszahl {}.",
    "sentence":"Es war {}. Antworte nur mit der Jahreszahl.",
    "question":"Das Jahr war {}.\nFrage: Welches Jahr war es?\nAntwort:",
    "new":"Im Jahr {} war es.\nFrage: Welches Jahr war es?\nAntwort:",
    "long":"Das Jahr war {}. Es war das Jahr. Es war das Jahr.\nFrage: Welches Jahr war es?\nAntwort:",
}
TRAIN = ("end","period","sentence","question")
HASHES = {
    "mixed":"4fae048d85d4f2a4c5f88159780498d9b8a34ec1a27c2d901301e9c94a5c429c",
    "end":"f6e8f3168efd638f5451e38a5e78d393786d672c0a33f30bdfe8b018d2b5fc43",
}


@dataclass(frozen=True)
class Case:
    group: str
    frame: str
    year: str
    limit: int = 16

    @property
    def key(self):
        return f"{self.group}-{self.frame}-{self.year}"

    @property
    def prompt(self):
        return PROMPTS[self.frame].format(self.year)


def held(year):
    return sum(map(int,year))%5==0


def examples(variant):
    if variant not in HASHES:
        raise ValueError("unknown curriculum")
    for n in range(1000,2100):
        y=str(n)
        if held(y):
            continue
        for frame in TRAIN:
            yield Case("train",frame if variant=="mixed" else "end",y)


def panel():
    for n in range(1000,2100):
        y=str(n)
        if not held(y):
            continue
        # The next digit (mod 10) gives a nearby seen control for every held number.
        other=y[:3]+str((int(y[3])+1)%10)
        for frame in PROMPTS:
            yield Case("unseen",frame,y)
            if frame in TRAIN:
                yield Case("seen",frame,other)


def corpus(variant):
    return "".join(practice.escape(c.prompt)+"\t"+c.year+"\n" for c in examples(variant))


def check_slow(state):
    if (len(state)!=3 or not all(math.isfinite(x) for x in state)
            or not 0<=state[0]<=1):
        raise ValueError("invalid slow state")
    return state


def recipe(variant,seed,epochs=16,slow=None,drift=None,fine_drift=None):
    if variant not in HASHES or epochs not in (16,48):
        raise ValueError("unexpected copy recipe")
    args=programs.recipe(seed)
    args[0]=epochs
    args[6]=0.005
    args+=["--cuda-pad",16]
    if slow is not None:
        args+=["--slow-state",*check_slow(slow)]
    if drift is not None and fine_drift is not None:
        raise ValueError("choose a single drift schedule")
    for option,limit in (("--slow-drift",drift),("--fine-slow-drift",fine_drift)):
        if limit is None:
            continue
        if slow is None or slow[0]>=1 or not math.isfinite(limit) or limit<0:
            raise ValueError("drift limit needs shared contractive slow state")
        args+=[option,limit]
    return args


def schedule(variant,order,epochs):
    if order=="mixed":
        return None
    if variant!="mixed" or order not in ("short","delayed") or epochs%4:
        raise ValueError("use complete mixed four-frame data for staged training")
    rows=list(examples(variant))
    n=len(rows)
    # Keep the original text, tokenizer, same number of updates per epoch
    # and identical total exposure of every prompt. Duplicate batches may
    # share questions, a difference from the mixed control.
    first=0 if order=="short" else 2
    def twice(offset):
        return [(i,i+2) for i in range(offset,n,4)]*2
    return ([twice(first)]*(epochs//4) + [twice(2-first)]*(epochs//4)
            + [[(0,n)]]*(epochs//2))


def fit(directory,variant,args):
    settings=recipe(variant,args.seed,args.epochs,args.slow_state,args.slow_drift,args.fine_slow_drift)
    lessons=schedule(variant,args.order,args.epochs)
    text=corpus(variant)
    if years.data.sha(text)!=HASHES[variant]:
        raise ValueError("unexpected copy corpus")
    directory.mkdir(parents=True,exist_ok=False)
    (directory/"train.tsv").write_text(text,encoding="utf-8")
    if lessons:
        settings.extend(["--lessons","plan.txt"])
        (directory/"plan.txt").write_text(audit.lesson_text(lessons,len(text.splitlines())),encoding="utf-8")
    checkpoint=jobs.train(directory,settings,binary=args.binary,device=args.device)
    with checkpoint.with_suffix(".tsv").open() as f:
        curve=list(csv.DictReader(f,delimiter="\t"))
    meta=json.loads(checkpoint.with_suffix(".meta").read_text())
    return checkpoint,dict(variant=variant,seed=args.seed,epochs=args.epochs,order=args.order,
                           slow=args.slow_state,drift=args.slow_drift,fine_drift=args.fine_slow_drift,
                           metadata=meta,curve=curve)


def grade(c,r):
    answer=r["text"]
    if (r["prompt"]!=c.prompt or r["key"]!=c.key or not 1<=r["tokens"]<=c.limit
            or r["prompt_tokens"]<1 or r["stop"] not in ("stop","length","invalid")):
        raise ValueError("unmatched copy response")
    valid=r["stop"]=="stop" and bool(years.YEAR.fullmatch(answer))
    exact=valid and answer==c.year
    match=[int(i<len(answer) and answer[i]==d) for i,d in enumerate(c.year)]
    return dict(stop=int(r["stop"]=="stop"),valid=int(valid),exact=int(exact),
                **{f"d{i+1}":x for i,x in enumerate(match)})


def report(run):
    meta=run["training"]["metadata"]
    v=run["training"]["variant"]
    seed=run["training"]["seed"]
    slow=run["training"].get("slow")
    drift=run["training"].get("drift")
    late=run["training"].get("fine_drift")
    settings=recipe(v,seed,run["training"].get("epochs",16),slow,drift,late)
    if late is not None:
        print("fine slow drift limit",late)
    if drift is not None:
        print("slow drift limit",drift)
    data=[(c.prompt,c.year) for c in examples(v)]
    curve=run["training"]["curve"]
    order=run["training"].get("order","mixed")
    lessons=schedule(v,order,settings[0])
    if lessons:
        settings.extend(["--lessons","plan.txt"])
    audit.inspect_run(meta,curve,[],data,[],"practice",lessons=lessons)
    for row in curve:
        keys=("slow_retention","slow_input","slow_coupling")
        if any((k in row)!=(slow is not None) for k in keys):
            raise ValueError("unexpected slow state fields")
        if slow is not None:
            check_slow([float(row[k]) for k in keys])
    c=curve[-1]
    if slow is not None:
        print("slow start/end",*slow,"to",*(c[k] for k in keys))
    if (meta["training_sha256"]!=HASHES[v] or run["sha256"]!=meta["sha256"] or run["engine_sha256"]!=meta["engine_sha256"]
            or meta["settings"]!=list(map(str,settings))
            or int(c["targets"])!=settings[0]*len(data)*5 or run["options"]!=["--device",str(meta["device"]),"batch"]):
        raise ValueError("unmatched training/inference identity")
    print(v,order,seed,"updates, transitions, targets, nll",*[c[k] for k in ("update","transitions","targets","train_nll")],
          "cells, edges",c["neurons"],c["edges"],"s, KiB, MiB",meta["elapsed_s"],meta["peak_rss_kib"],meta["sampled_peak_mib"])
    print("generation s, KiB",run["elapsed_s"],run["peak_rss_kib"])
    results={}
    for case,r in zip(panel(),run["records"],strict=True):
        counts=results.setdefault((case.group,case.frame),Counter())
        counts.update(grade(case,r))
        counts["n"]+=1
    print("group frame N stop valid exact digit1 digit2 digit3 digit4")
    for (g,f),z in results.items():
        print(g,f,*[z[k] for k in ("n","stop","valid","exact","d1","d2","d3","d4")])
    return results


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path)
    cli.add_argument("--train",type=Path)
    cli.add_argument("--variant",choices=("mixed","end"),default="mixed")
    cli.add_argument("--order",choices=("mixed","short","delayed"),default="mixed")
    cli.add_argument("--binary",type=Path,default=Path("target/release/examples/neural_dialog"))
    cli.add_argument("--device",type=int,default=0)
    cli.add_argument("--seed",type=int,default=16461)
    cli.add_argument("--epochs",type=int,default=16,choices=(16,48))
    cli.add_argument("--slow-state",nargs=3,type=float,metavar=("RETENTION","GAIN","COUPLING"))
    budget=cli.add_mutually_exclusive_group()
    budget.add_argument("--slow-drift",type=float)
    budget.add_argument("--fine-slow-drift",type=float)
    args=cli.parse_args()
    if args.train:
        if args.archive.exists():
            cli.error("use fresh paths")
        args.checkpoint,training=fit(args.train,args.variant,args)
        args.plain=False
        args.label=args.variant+"-"+args.order+"-"+str(args.seed)
        run=engines.direct(args,list(panel()))
        run["training"]=training
        with args.archive.open("xb") as f:
            f.write(gzip.compress(json.dumps(run,sort_keys=True,separators=(",",":")).encode(),mtime=0))
    else:
        run=json.loads(gzip.decompress(args.archive.read_bytes()))
    report(run)


if __name__=="__main__":
    main()
