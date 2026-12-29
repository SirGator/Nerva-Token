"""Train byte-port neural models and grade both orientations of unseen names."""
import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path

import assistant_run as engines
import dialog_identifiers as task
import dialog_programs as p
import dialog_results as audit
import dialog_train as jobs
import dialog_wording_runs as w


PANEL="d2a72ee75fe00c47fb159844e9285d06cdf6f6c146a9944f6ddd60ed7bfd4372"
HASHES={
    "twin":"4894399f92d4bb70383118d55574a4171e2d4607258593f791a392703082f3c4",
    "pair":"14aca55856c6811c29c3f8e968eed23d6d1b92bc4a3fb2dc2b038b0a30123514",
}


def recipe(seed):
    settings=w.recipe(seed)
    settings[0]=18
    settings[2]=0
    return settings


def corpus(variant):
    text=task.corpus(variant)
    if p.sha(text)!=HASHES[variant]:
        raise ValueError("unexpected training rows")
    return text


def fit(args):
    directory=args.train
    text=corpus(args.variant)
    directory.mkdir(parents=True,exist_ok=False)
    (directory/"train.tsv").write_text(text,encoding="utf-8")
    model=jobs.train(directory,recipe(args.seed),binary=args.binary,device=args.device,checkpoint_every=6)
    with model.with_suffix(".tsv").open() as f:
        curve=list(csv.DictReader(f,delimiter="\t"))
    meta=json.loads(model.with_suffix(".meta").read_text())
    return model,dict(variant=args.variant,seed=args.seed,metadata=meta,curve=curve)


def verify(result,run):
    m,c=run["metadata"],run["curve"][-1]
    text=corpus(run["variant"])
    if (m["training_sha256"]!=p.sha(text) or m["sha256"]!=result["sha256"]
            or m["engine_sha256"]!=result["engine_sha256"]
            or m["settings"]!=list(map(str,recipe(run["seed"])))
            or int(c["transitions"])!=718396*18 or int(c["targets"])!=65646*18):
        raise ValueError("training or evaluation identity mismatch")
    pairs=[tuple(s.split("\t")) for s in text.splitlines()]
    audit.inspect_run(m,run["curve"],[],pairs,[],"practice")
    print("train",run["variant"],run["seed"],c["update"],c["transitions"],c["targets"],c["train_nll"],
          c["neurons"],c["edges"],m["elapsed_s"],m["peak_rss_kib"],m["sampled_peak_mib"],
          m["sha256"][:12])


def prompts():
    letters=list(task.panel())
    if p.fingerprint(letters)!=PANEL:
        raise ValueError("letter panel changed")
    return [*w.prompts(),*letters]


def letters(rows):
    scores=Counter()
    for i,(case,row) in enumerate(zip(task.panel(),rows,strict=True)):
        grade=p.grade(case,row)
        scores+=grade
        if grade["parsed"]:
            name=p.parts(row["text"])[0]
            scores["reverse"]+=name==case.name[::-1]
            scores["doubled"]+=name in (case.name[0]*2,case.name[1]*2)
            scores["single"]+=name in tuple(case.name)
        if i%2==0:
            previous=grade
            response=row["text"],row["stop"]
        else:
            scores["unchanged"]+=response==(row["text"],row["stop"])
            for field in ("correct","name"):
                scores["pair_"+field]+=grade[field]*previous[field]
    return scores


def score(result):
    if result["panel"]!=[w.base.ALL,w.PANEL,PANEL]:
        raise ValueError("wrong panel")
    if "identifiers" in result:
        verify(result,result["identifiers"])
    rows=result["records"]
    n=len(w.prompts())
    w.score(dict(result,panel=result["panel"][:2],records=rows[:n]))
    totals=letters(rows[n:])
    fields="total parsed correct exact name op number reverse doubled single invalid length unchanged pair_name pair_correct"
    print(fields)
    print(*(totals[k] for k in fields.split()))
    return totals


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path)
    opt=cli.add_mutually_exclusive_group()
    opt.add_argument("--train",type=Path)
    opt.add_argument("--checkpoint",type=Path)
    cli.add_argument("--variant",choices=task.VARIANTS)
    cli.add_argument("--label")
    cli.add_argument("--seed",type=int,default=16464)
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
    result["panel"]=[w.base.ALL,w.PANEL,PANEL]
    if args.train:
        result["identifiers"]=details
    score(result)
    with args.archive.open("xb") as f:
        data=json.dumps(result,ensure_ascii=False,separators=(",",":")).encode()
        f.write(gzip.compress(data,mtime=0))


if __name__=="__main__":
    main()
