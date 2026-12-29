"""Vary lexical boundaries only, with and without the selected cell update."""
import argparse
import gzip
import json
from pathlib import Path
import subprocess
import sys

import dialog_contrast as probes
import dialog_gate as gate
import dialog_practice as practice
import dialog_results as audit
import dialog_train as jobs


def recipes():
    for name,start in [("reference",None),("mixed",(-1,4,-0.5))]:
        yield name,gate.settings(16452,start)+["--separate-spaces"]


def run(args):
    if args.train.exists() or args.archive.exists():
        raise FileExistsError("use fresh paths")
    args.probes.mkdir(exist_ok=True,parents=True)
    for name,_ in recipes():
        if (args.probes/f"spaces-{name}.json.gz").exists():
            raise FileExistsError("use fresh probe paths")
    practice.write(args.train)
    for name,recipe in recipes():
        checkpoint=jobs.train(args.train,recipe,binary=args.binary,device=args.device)
        rows=practice.run(checkpoint,args.binary,args.device)
        practice.report(rows)
        with checkpoint.with_suffix(".json").open("x",encoding="utf-8") as f:
            print(json.dumps(rows,ensure_ascii=False),file=f)
        subprocess.run([sys.executable,"-B",Path(probes.__file__),args.probes/f"spaces-{name}.json.gz",
                        "--model",checkpoint,"--binary",args.binary],check=True)
    audit.export("practice",args.train,args.archive)


def report(args):
    doc=json.loads(gzip.decompress(args.archive.read_bytes()))
    audit.report(doc)
    runs={tuple(r["metadata"]["settings"]):r for r in doc["results"]}
    if len(runs)!=2:
        raise ValueError("unexpected number of models")
    for name,recipe in recipes():
        run=runs[tuple(map(str,recipe))]
        meta=run["metadata"]
        print(name,*gate.metrics(run["answers"]),run["curve"][-1]["transitions"],
              run["curve"][-1]["targets"],run["curve"][-1]["neurons"])
        probe=json.loads(gzip.decompress((args.probes/f"spaces-{name}.json.gz").read_bytes()))
        if probe["model"]!=meta["sha256"] or probe["engine"]!=meta["engine_sha256"]:
            raise ValueError("model or engine mismatch")
        probes.summarize(probe)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path)
    cli.add_argument("--train",type=Path)
    cli.add_argument("--binary",type=Path,default=Path("target/release/examples/neural_dialog"))
    cli.add_argument("--device",type=int,default=0)
    cli.add_argument("--probes",type=Path,default=Path(__file__).resolve().parents[1]/"dialog-contrast")
    args=cli.parse_args()
    if args.train:
        run(args)
    report(args)
