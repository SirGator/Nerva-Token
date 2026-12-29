"""Train only on the reserved year-training paragraphs and measure CUDA padding costs."""
import argparse
import csv
import json
from pathlib import Path

import dialog_program_runs as programs
import dialog_results as audit
import dialog_train as jobs
import german_years as years

HASHES = {32:"dbaa63b67a5ddbf4040a1b05d92db6b9c8444a4aab2c39ebda65361e7a6abb94",
          421:"d0755249115a26b5b7079a0fa2377d182b510ea0c53dc78d3476cd8ae1dd9715"}


def recipe(n,limit,variant="standard"):
    if variant not in ("standard","adam"):
        raise ValueError("unknown bias optimizer")
    settings=programs.recipe(16460)
    settings[0:3]=[2,8,256] if n==32 else [12,16,256]
    settings[6]=0.005
    return settings+["--cuda-pad",limit]+(["--bias-adam",1] if variant=="adam" else [])


def run(root,rows,binary,device,limit,variant="standard"):
    n=len(rows)
    text=years.training_text(rows)
    if years.data.sha(text)!=HASHES[n]:
        raise ValueError("unexpected training rows")
    root.mkdir(parents=True,exist_ok=False)
    with (root/"train.tsv").open("x",encoding="utf-8") as f:
        f.write(text)
    model=jobs.train(root,recipe(n,limit,variant),binary=binary,device=device,
                     checkpoint_every=3 if n==421 else None)
    with model.with_suffix(".tsv").open() as f:
        curve=list(csv.DictReader(f,delimiter="\t"))
    meta=json.loads(model.with_suffix(".meta").read_text())
    audit.inspect_run(meta,curve,[],[(r.case().prompt,r.year) for r in rows],[],"practice")
    return dict(meta=meta,curve=curve,variant=variant)


def identical(runs):
    # Timing varies across processes. Check all other recorded fields at every update.
    def history(run):
        return [{k:v for k,v in x.items() if k!="seconds"} for x in run["curve"]]
    return (len(runs)==4 and len({r["meta"]["sha256"] for r in runs})==1
            and all(history(r)==history(runs[0]) for r in runs[1:]))


def report(runs,require_identical=False):
    if require_identical and not identical(runs):
        raise ValueError("padded training changed the graph or learning curve")
    n=32 if len(runs)==4 else 421
    limits=[0,128,128,0] if n==32 else [128]
    if len({r["meta"]["engine_sha256"] for r in runs})!=1:
        raise ValueError("engine changed")
    for run,limit in zip(runs,limits,strict=True):
        m=run["meta"]
        c=run["curve"][-1]
        variant=run.get("variant","standard")
        if n==32 and variant!="standard":
            raise ValueError("the padding pilot uses plain bias SGD")
        args=recipe(n,limit,variant)
        if (m["training_sha256"]!=HASHES[n] or m["settings"]!=list(map(str,args))
                or int(c["targets"])!=n*args[0]*5 or c["phase"]!="FineTuning"
                or int(c["update"])!=args[0]*((n+args[1]-1)//args[1])):
            raise ValueError("training recipe mismatch")
        print(limit,c["transitions"],c["targets"],c["train_nll"],c["neurons"],c["edges"],
              m["elapsed_s"],m["peak_rss_kib"],m["sampled_peak_mib"],
              round(int(c["transitions"])/m["elapsed_s"],2),m["sha256"][:12])
    if n==32:
        if len({r["curve"][-1]["transitions"] for r in runs})!=1:
            raise ValueError("padded steps were counted")
        t=[r["meta"]["elapsed_s"] for r in runs]
        print("speed ratio",(t[0]+t[3])/(t[1]+t[2]))
        print("identical curves and exports",identical(runs))
        print("matching repeats",*[runs[i]["meta"]["sha256"]==runs[3-i]["meta"]["sha256"] for i in [0,1]])
        print("largest window loss gap",max(abs(float(x["train_nll"])-float(y["train_nll"]))
              for x,y in zip(runs[0]["curve"],runs[1]["curve"],strict=True)))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path)
    cli.add_argument("--train",type=Path)
    cli.add_argument("--data",type=Path)
    control=cli.add_mutually_exclusive_group()
    control.add_argument("--pilot",action="store_true")
    control.add_argument("--adam",action="store_true")
    cli.add_argument("--device",type=int,default=0)
    cli.add_argument("--binary",type=Path,default=Path("target/release/examples/neural_dialog"))
    args=cli.parse_args()
    if args.train:
        if args.data is None or args.archive.exists() or args.train.exists():
            cli.error("need --data and fresh paths")
        rows=years.inventory(args.data)["train"]
        if args.pilot:
            runs=[run(args.train/str(i),rows[:32],args.binary,args.device,p)
                  for i,p in enumerate([0,128,128,0])]
        else:
            runs=[run(args.train,rows,args.binary,args.device,128,"adam" if args.adam else "standard")]
        report(runs,require_identical=args.pilot)
        with args.archive.open("x") as f:
            print(json.dumps(runs,indent=2,sort_keys=True),file=f)
    else:
        report(json.loads(args.archive.read_text()))


if __name__=="__main__":
    main()
