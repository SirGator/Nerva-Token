"""Record the training invocation, input hash, graph hash and process costs."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def loss_field(settings):
    return "train_objective" if "--contrast-prefix" in settings else "train_nll"


def recipe_stem(recipe):
    settings = list(map(str,recipe))
    stem="-".join(settings)
    if any(c in stem for c in "/\\") or len(recipe)<9:
        raise ValueError("invalid experiment name")
    # The longest extension is ".meta". Keep existing short names and
    # retain the full invocation inside the metadata in both cases.
    if len(os.fsencode(stem+".meta"))>255:
        return "run-"+hashlib.sha256(json.dumps(settings).encode()).hexdigest()
    return stem


def train(directory,recipe,*,source=None,binary=Path("target/release/examples/neural_dialog"),device=0,
          checkpoint_every=None,inspect_tail=None):
    source = source or directory/"train.tsv"
    stem=recipe_stem(recipe)
    path=directory/(stem+".tsv")
    weights=directory/(stem+".nvt")
    metadata=directory/(stem+".meta")
    if any(x.exists() for x in (metadata,path,weights)):
        raise ValueError("use a new training path")
    directory.mkdir(parents=True,exist_ok=True)
    data = dict(training_sha256=digest(source),engine_sha256=digest(binary),
                settings=[str(x) for x in recipe],device=device)
    if "--background" in data["settings"]:
        idx=data["settings"].index("--background")
        data["background_sha256"]=digest(source.parent/data["settings"][idx+1])
    if "--cutpoints" in data["settings"]:
        idx=data["settings"].index("--cutpoints")
        data["cutpoints_sha256"]=digest(source.parent/data["settings"][idx+1])
    if "--lexicon" in data["settings"]:
        idx=data["settings"].index("--lexicon")
        data["lexicon_sha256"]=digest(source.parent/data["settings"][idx+1])
    if "--lessons" in data["settings"]:
        idx=data["settings"].index("--lessons")
        data["lessons_sha256"]=digest(source.parent/data["settings"][idx+1])
    if "--prompt-merges" in data["settings"]:
        idx=data["settings"].index("--prompt-merges")
        data["prompt_merges_sha256"]=digest(source.parent/data["settings"][idx+1])
    if "--target-prefix" in data["settings"]:
        idx=data["settings"].index("--target-prefix")
        data["target_prefix_sha256"]=digest(source.parent/data["settings"][idx+1])
    cmd = [binary,"--device",str(device),"train",source,weights,*data["settings"]]
    if checkpoint_every is not None:
        if type(checkpoint_every) is not int or checkpoint_every<1:
            raise ValueError("use a positive checkpoint interval")
        data["checkpoint_every"]=checkpoint_every
        cmd+=["--save-every",str(checkpoint_every),directory/"snapshots"]
    if inspect_tail is not None:
        if type(inspect_tail) is not int or inspect_tail<1:
            raise ValueError("use a positive final update count")
        data["inspect_tail"]=inspect_tail
        cmd+=["--inspect-tail",str(inspect_tail),directory/"tail"]
    with path.open("x") as output, tempfile.TemporaryFile(mode="w+") as tmp:
        started=time.monotonic()
        with subprocess.Popen(cmd,stdout=output) as child:
            with subprocess.Popen(["nvidia-smi","--query-compute-apps=pid,used_memory",
                  "--format=csv,noheader,nounits","--loop-ms=500"],stdout=tmp) as monitor:
                try:
                    _,status,usage=os.wait4(child.pid,0)
                    child.returncode=os.waitstatus_to_exitcode(status)
                finally:
                    monitor.terminate()
            if child.returncode:
                raise subprocess.CalledProcessError(child.returncode,cmd)
        elapsed=time.monotonic()-started
        tmp.seek(0)
        samples=[int(r[1]) for r in csv.reader(tmp) if len(r)==2 and r[0]==str(child.pid) and r[1].strip().isdigit()]
    with path.open() as handle:
        log=list(csv.DictReader(handle, delimiter="\t"))
    field=loss_field(data["settings"])
    if ([row["phase"] for row in log][-1]!="FineTuning" or
            not all(math.isfinite(float(row[field])) for row in log)):
        raise ValueError("incomplete or non-finite trajectory")
    data.update(sha256=digest(weights),bytes=weights.stat().st_size,
                elapsed_s=round(elapsed,6),cpu_s=round(usage.ru_utime+usage.ru_stime,6),
                peak_rss_kib=usage.ru_maxrss,samples=len(samples),sampled_peak_mib=max(samples,default=None))
    with metadata.open("x") as f:
        print(json.dumps(data,sort_keys=True,indent=2),file=f)
    print(weights.name,log[-1][field],round(elapsed,2),"s",flush=True)
    return weights


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    cli.add_argument("recipe",nargs="+")
    cli.add_argument("--source",type=Path)
    cli.add_argument("--device",type=int,default=0)
    cli.add_argument("--binary",type=Path,default=Path("target/release/examples/neural_dialog"))
    args=cli.parse_args()
    train(args.directory,args.recipe,source=args.source,binary=args.binary,device=args.device)
