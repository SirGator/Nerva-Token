"""Replay complete three-phase jobs with either ordering of CUDA edge states."""
import argparse
import csv
import gzip
import json
from pathlib import Path
from statistics import median

import dialog_results as audit
import dialog_train as jobs
import dialog_wording_runs as python
import dialog_year_copy as years

# The pilot is one unbalanced repetition during another process.
# Replications reverse ABBA to balance the order of invocations.
DIALOGS={f"turns{turns}":turns for turns in (1,2,4,8)}
PLANS={
    "dialogs": (512, [False,True,True,False], list(DIALOGS)),
    "pilot": (256, [True,False], ["python"]),
    "repeat": (512, [False,True,True,False,True,False,False,True], ["python","years"]),
}


def setup(name,n):
    if name in DIALOGS:
        rows,settings=setup("python",n)
        settings[1]=64
        settings[settings.index("--cuda-pad")+1]=1024
        if DIALOGS[name]>1:
            settings+=["--turns",DIALOGS[name]]
        return rows,settings
    if name=="python":
        rows=list(python.task.samples("crossed"))
        settings=python.recipe(16463)
        pairs=[(r.prompt,r.answer) for r in rows]
    elif name=="years":
        rows=list(years.examples("mixed"))
        settings=years.recipe("mixed",16461,48,[0.95,0.05,-0.75],0.02)
        pairs=[(r.prompt,r.year) for r in rows]
    else:
        raise ValueError("unexpected workload")
    settings[0]=4
    indices=sorted(range(len(rows)),key=lambda i:python.p.sha("packed/"+str(i)))[:n]
    return [pairs[i] for i in indices],settings


def format_pairs(data):
    return "".join(audit.practice.escape(q)+"\t"+audit.practice.escape(a)+"\n" for q,a in data)


def record(checkpoint):
    with checkpoint.with_suffix(".tsv").open() as f:
        curve=list(csv.DictReader(f,delimiter="\t"))
    meta=json.loads(checkpoint.with_suffix(".meta").read_text())
    if meta["sha256"]!=jobs.digest(checkpoint) or meta["bytes"]!=checkpoint.stat().st_size:
        raise ValueError("model has changed")
    return dict(curve=curve,meta=meta)


def measure(directory,plan,device,binary):
    n,order,names=PLANS[plan]
    archive={"plan":plan,"experiments":{}}
    for name in names:
        data,recipe=setup(name,n)
        result=archive["experiments"][name]=[]
        for i,packed in enumerate(order):
            prefix=directory if plan=="pilot" else directory/name
            path=prefix/f"{i}-{int(packed)}"
            if plan=="pilot" and (path/"train.tsv").is_file():
                checkpoint,=path.glob("*.nvt")
            else:
                path.mkdir(exist_ok=False,parents=True)
                (path/"train.tsv").write_text(format_pairs(data),encoding="utf-8")
                settings=recipe+(["--cuda-interleave"] if packed else [])
                checkpoint=jobs.train(path,settings,binary=binary,device=device)
            result.append(record(checkpoint))
    return archive


def check_run(run,data,recipe,packed):
    meta,curve=run["meta"],run["curve"]
    audit.inspect_run(meta,curve,[],data,[],"practice")
    if (meta["settings"]!=list(map(str,recipe))+(["--cuda-interleave"] if packed else [])
            or len(curve)!=16 or meta.get("device") is None
            or meta["samples"]<=0 or meta["sampled_peak_mib"]<=0):
        raise ValueError("unmatched settings or incomplete timing samples")
    return (meta["sha256"],meta["bytes"],
            [{k:v for k,v in row.items() if k!="seconds"} for row in curve])


def report(archive):
    n,order,names=PLANS[archive["plan"]]
    if set(archive["experiments"])!=set(names):
        raise ValueError("missing scenario")
    engines=set()
    for name in names:
        data,recipe=setup(name,n)
        times=[[],[]]
        peaks=[[],[]]
        memory=[[],[]]
        reference=None
        for packed,run in zip(order,archive["experiments"][name],strict=True):
            state=check_run(run,data,recipe,packed)
            if reference is None:
                reference=state
            if state!=reference:
                raise ValueError("training path, counters or final model differ")
            meta=run["meta"]
            engines.add((meta["engine_sha256"],meta["device"]))
            times[packed].append(meta["elapsed_s"])
            peaks[packed].append(meta["sampled_peak_mib"])
            memory[packed].append(meta["peak_rss_kib"])
        sha,size,curve=reference
        row=curve[-1]
        print(name,sha,size,*(row[k] for k in ("update","transitions","targets","neurons","edges")))
        for i in (0,1):
            print(i, "median seconds",round(median(times[i]),5),
                  "max KiB, MiB",max(memory[i]),max(peaks[i]),"series",*times[i])
        print("median reference / interleaved",round(median(times[0])/median(times[1]),4))
    if len(engines)!=1:
        raise ValueError("different binary or device")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path)
    cli.add_argument("--train",type=Path)
    cli.add_argument("--plan",choices=PLANS,default="repeat")
    cli.add_argument("--device",type=int,default=0)
    cli.add_argument("--binary",type=Path,default=Path("target/release/examples/neural_dialog"))
    args=cli.parse_args()
    if not args.train:
        report(json.loads(gzip.decompress(args.archive.read_bytes())))
        return
    if args.archive.exists():
        cli.error("new archive required")
    archive=measure(args.train,args.plan,args.device,args.binary)
    report(archive)
    with args.archive.open("xb") as f:
        f.write(gzip.compress(json.dumps(archive,separators=(",",":")).encode(),mtime=0))


if __name__=="__main__":
    main()
