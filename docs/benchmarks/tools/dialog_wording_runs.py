"""Train German expression generators and audit free generation from unseen prompts."""
import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path

import assistant_run as engines
import dialog_program_runs as base
import dialog_programs as p
import dialog_results as audit
import dialog_train as jobs
import dialog_wording as task

PANEL="ec7216ec9775551654e176b115781468859961a0aef536eb883a53c3de29b857"
HASHES={
    "linked":"bfb6bedb27075b6bbec9b6d7325f89c84faf5154c031e3e8a50c1aa7cb167ac0",
    "crossed":"76a83f67648b8096a417c5a14985889169142e3568990e2ac948f210a951f7dd",
}


def recipe(seed):
    settings=base.recipe(seed)
    settings[0]=24
    settings[6]=0.005
    return settings+["--cuda-pad",16,"--bias-adam",1]


def fit(args):
    return fit_text(args,task.corpus(args.variant),HASHES,recipe(args.seed))


def fit_text(args,text,hashes,settings):
    directory=args.train
    if p.sha(text)!=hashes[args.variant]:
        raise ValueError("unexpected training rows")
    directory.mkdir(parents=True,exist_ok=False)
    (directory/"train.tsv").write_text(text,encoding="utf-8")
    model=jobs.train(directory,settings,binary=args.binary,device=args.device,checkpoint_every=6)
    with model.with_suffix(".tsv").open() as f:
        curve=list(csv.DictReader(f,delimiter="\t"))
    meta=json.loads(model.with_suffix(".meta").read_text())
    return model,dict(variant=args.variant,seed=args.seed,metadata=meta,curve=curve)


def verify(result,run):
    verify_text(result,run,task.corpus(run["variant"]),HASHES,recipe(run["seed"]))


def verify_text(result,run,text,hashes,settings):
    m,c=run["metadata"],run["curve"][-1]
    if (m["training_sha256"]!=p.sha(text) or p.sha(text)!=hashes[run["variant"]]
            or m["sha256"]!=result["sha256"] or m["engine_sha256"]!=result["engine_sha256"]
            or m["settings"]!=list(map(str,settings))):
        raise ValueError("training or evaluation identity mismatch")
    pairs=[tuple(s.split("\t")) for s in text.splitlines()]
    audit.inspect_run(m,run["curve"],[],pairs,[],"practice")
    print("train",run["variant"],run["seed"],c["update"],c["transitions"],c["targets"],c["train_nll"],
          c["neurons"],c["edges"],m["elapsed_s"],m["peak_rss_kib"],m["sampled_peak_mib"],
          m["sha256"][:12])


def prompts():
    fresh=list(task.fresh())
    if p.fingerprint(fresh)!=PANEL:
        raise ValueError("new panel changed")
    return [*base.panel()[0],*fresh]


def score(result):
    if (result["panel"]!=[base.ALL,PANEL] or min(result["elapsed_s"],result["peak_rss_kib"])<=0):
        raise ValueError("wrong panel or missing cost")
    if "wording" in result:
        verify(result,result["wording"])
    n=len(base.panel()[0])
    rows=result["records"]
    past,shared=base.score(dict(result,panel=base.ALL,records=rows[:n]))
    fresh=Counter()
    for task_case,record in zip(prompts()[n:],rows[n:],strict=True):
        fresh+=p.grade(task_case,record)
    print("fresh",*(fresh[k] for k in ("total","correct","exact","parsed","name","op","number",
                                       "invalid","length","format_only")))
    return past,shared,fresh


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path)
    opt=cli.add_mutually_exclusive_group()
    opt.add_argument("--train",type=Path)
    opt.add_argument("--checkpoint",type=Path)
    cli.add_argument("--variant",choices=task.VARIANTS)
    cli.add_argument("--label")
    cli.add_argument("--seed",type=int,default=16463)
    cli.add_argument("--device",type=int)
    cli.add_argument("--binary",type=Path,default=Path("target/release/examples/neural_dialog"))
    cli.set_defaults(plain=False)
    args=cli.parse_args()
    if not args.train and not args.checkpoint:
        score(json.loads(gzip.decompress(args.archive.read_bytes())))
        return
    if args.archive.exists():
        cli.error("new archive path required")
    if args.train:
        if not args.variant or args.device is None:
            cli.error("--train requires a variant and device")
        args.label=f"{args.variant}-{args.seed}"
        args.checkpoint,details=fit(args)
    elif not args.label:
        cli.error("name the comparison checkpoint")
    result=engines.direct(args,prompts())
    result["panel"]=[base.ALL,PANEL]
    if args.train:
        result["wording"]=details
    score(result)
    with args.archive.open("xb") as f:
        data=json.dumps(result,ensure_ascii=False,separators=(",",":")).encode()
        f.write(gzip.compress(data,mtime=0))


if __name__=="__main__":
    main()
