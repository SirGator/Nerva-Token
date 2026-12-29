"""Move the same unrelated training substrings after the first fact or name."""
import argparse
import contextlib
import gzip
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

import dialog_background as background
import dialog_gate as gate
import dialog_interruption as interruption
import dialog_practice as practice
import dialog_results as audit
import dialog_train as jobs
import german_reading as german


def cutpoints():
    offsets=[]
    for group,split,q,_ in practice.inventory():
        if split!="train":
            continue
        lead,mark,_=q.partition(". ")
        offsets.append(len((lead+".").encode()) if mark and group in ("change","fact") else 0)
    if len(offsets)!=6130 or sum(i>0 for i in offsets)!=960:
        raise ValueError("unexpected number of interruptions")
    return "".join(f"{n}\n" for n in offsets)


def plans():
    for name,args in background.plans(16452):
        if name in ("history","combined"):
            yield name,args+["--cutpoints","offsets.txt"]


def measure(binary,path,out):
    subprocess.run([sys.executable,"-B",Path(interruption.__file__),out,
                    "--model",path,"--binary",binary],check=True)
    return json.loads(gzip.decompress(out.read_bytes()))


def report(data):
    with contextlib.redirect_stdout(io.StringIO()):
        audit.report(data)
    recipes={tuple(map(str,args)):name for name,args in plans()}
    if len(data["results"])!=len(recipes) or set(data["trials"])!=set(recipes.values()):
        raise ValueError("missing trial")
    for run in data["results"]:
        meta=run["metadata"]
        name=recipes[tuple(meta["settings"])]
        trial=data["trials"][name]
        if (trial["sha256"]!=meta["sha256"] or trial["engine_sha256"]!=meta["engine_sha256"]
                or meta["background_sha256"]!=background.DIGEST
                or meta["cutpoints_sha256"]!=german.sha(cutpoints())
                or trial["options"]!=["batch"]):
            raise ValueError("mismatched model, input or device")
        last=run["curve"][-1]
        if (last["transitions"],last["targets"])!=("1503376","255000"):
            raise ValueError("changed training budget")
        print(name,meta["elapsed_s"],meta["peak_rss_kib"],meta["sampled_peak_mib"],
              last["train_nll"],gate.metrics(run["answers"]))
        interruption.report(trial)


def train(args):
    if args.train.exists() or args.archive.exists():
        raise FileExistsError("use fresh paths")
    text=background.background(args.data)
    practice.write(args.train)
    for name,content in [("background.txt",text),("offsets.txt",cutpoints())]:
        with (args.train/name).open("x",encoding="utf-8") as f:
            f.write(content)
    trials={}
    with ThreadPoolExecutor(1) as cpu:
        for name,recipe in plans():
            model=jobs.train(args.train,recipe,binary=args.binary,device=args.device)
            rows=practice.run(model,args.binary,args.device)
            practice.report(rows)
            with model.with_suffix(".json").open("x",encoding="utf-8") as f:
                print(json.dumps(rows,ensure_ascii=False),file=f)
            trials[name]=cpu.submit(measure,args.binary,model,args.train/f"{name}.json.gz")
    temp=args.train/"practice.json.gz"
    audit.export("practice",args.train,temp)
    data=json.loads(gzip.decompress(temp.read_bytes()))
    data.update(trials={name:trial.result() for name,trial in trials.items()})
    report(data)
    with args.archive.open("xb") as f:
        f.write(gzip.compress(json.dumps(data,ensure_ascii=False,separators=(",",":")).encode(),mtime=0))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path)
    cli.add_argument("--train",type=Path)
    cli.add_argument("--data",type=Path)
    cli.add_argument("--binary",type=Path,default=Path("target/release/examples/neural_dialog"))
    cli.add_argument("--device",type=int,default=0)
    args=cli.parse_args()
    if args.train:
        if args.data is None:
            cli.error("--train requires --data")
        train(args)
    else:
        report(json.loads(gzip.decompress(args.archive.read_bytes())))
