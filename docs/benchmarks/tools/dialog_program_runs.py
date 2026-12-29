"""Training, offline reference and replay for the German expression study."""
import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path

import assistant_run as engines
import dialog_background
import dialog_gate
import dialog_programs as programs
import dialog_results
import dialog_train as jobs

HASHES={"width":"4c5b5a39aac57cb8649d16b2ba524dd90ee040d98228a8756af9f06f09dd2eda",
        "fixed":"f31db73436038186cd9a8c71c571b249be1858a982e976b645f60b59251825c4",
        "varied":"a5cd49a1a5b1c2adb8368c376aa7c44798368e8adee9fda8f1ff7b5a04b58839"}
ALL="2c82143e8bd900b1e0359a1f8cd59f3ec4fcd0386c1f55854daf53b38da1f7ea"
SMALL="6fb37b5d0b3963b45a06b25a2e98d100c041b13e2d6fbb90cca8593540dbe1da"


def recipe(seed):
    settings=dialog_gate.settings(seed,(-1,4,-0.5))
    settings[1:3]=[32,256]
    return settings+["--separate-spaces"]+dialog_background.WRITES


def verify(meta,curve,variant):
    data=programs.corpus(variant)
    if meta["training_sha256"]!=programs.sha(data) or meta["training_sha256"]!=HASHES[variant]:
        raise ValueError("unexpected training data")
    pairs=[tuple(s.split("\t")) for s in data.splitlines()]
    dialog_results.inspect_run(meta,curve,[],pairs,[],"practice")


def fit(root,variant,settings,binary,device):
    if programs.write(root,variant)!=HASHES[variant]:
        raise ValueError("unexpected generated corpus")
    model=jobs.train(root,settings,binary=binary,device=device)
    meta=json.loads(model.with_suffix(".meta").read_text())
    with model.with_suffix(".tsv").open() as f:
        curve=list(csv.DictReader(f,delimiter="\t"))
    verify(meta,curve,variant)
    return model,dict(metadata=meta,curve=curve,variant=variant)


def panel():
    cases=list(programs.panel())
    sample=list(programs.subset(cases))
    if programs.fingerprint(cases)!=ALL or programs.fingerprint(sample)!=SMALL:
        raise ValueError("program panel changed")
    return cases,sample


def digit_error(target,actual):
    if not 10<=target<=99:
        raise ValueError("two-digit target required")
    x,y=divmod(target,10)
    if actual==target:
        return "correct_number"
    if actual in (x,y):
        return "one_given_digit"
    if actual==10*y+x:
        return "reversed_number"
    if actual in (11*x,11*y):
        return "repeated_digit"
    return "other_number"


def score(raw):
    cases,sample=panel()
    if raw["panel"]==SMALL:
        cases=sample
    elif raw["panel"]!=ALL:
        raise ValueError("unknown evaluation panel")
    print(raw["model"],"evaluation s",raw["elapsed_s"],"RSS KiB",raw["peak_rss_kib"])
    if "training" in raw:
        run=raw["training"]
        meta=run["metadata"]
        verify(meta,run["curve"],run["variant"])
        if (meta["sha256"]!=raw["sha256"] or meta["engine_sha256"]!=raw["engine_sha256"]
                or run["variant"] not in HASHES):
            raise ValueError("unexpected training/inference identity")
        last=run["curve"][-1]
        print("train",run["variant"],meta["settings"],"transitions/targets",last["transitions"],last["targets"],
              "nll",last["train_nll"],"neurons/edges",last["neurons"],last["edges"],
              "s,KiB,MiB",meta["elapsed_s"],meta["peak_rss_kib"],meta["sampled_peak_mib"])
    shared={c.key for c in sample}
    styles={hint:Counter() for _,hint in programs.FRAMES}
    styles["Nur ein Python-Ausdruck, bitte."]=Counter()
    fields=Counter()
    rows={group:Counter() for group in programs.GROUPS}
    part={group:Counter() for group in programs.GROUPS}
    for c,r in zip(cases,raw["records"],strict=True):
        result=programs.grade(c,r)
        rows[c.group]+=result
        if c.group=="paraphrase" and r["stop"]=="stop" and not r["text"]:
            fields["empty_paraphrase"]+=1
        if result["parsed"]:
            name,_,n=programs.parts(r["text"])
            if c.group=="digits":
                fields[digit_error(c.n,n)]+=1
                fields["single_digit"]+=0<=n<=9
                fields["two_digits"]+=10<=n<=99
                fields["one_of_two"]+=n in (c.n//10,c.n%10)
            elif c.group=="identifier":
                fields["seen_name"]+=name in programs.NAMES
        if c.key in shared:
            part[c.group]+=result
            hint,=[s for s in styles if s in c.prompt]
            styles[hint]+=result
    print("group n correct exact parsed name op number invalid limit common_correct common_n markdown_only common_markdown_only")
    for g,v in rows.items():
        print(g,*(v[k] for k in ("total","correct","exact","parsed","name","op","number","invalid","length")),
              part[g]["correct"],part[g]["total"],v["format_only"],part[g]["format_only"])
    print("all",sum(x["correct"] for x in rows.values()),len(cases),
          "common",sum(x["correct"] for x in part.values()),len(sample))
    print("diagnostics",dict(fields))
    for hint,values in styles.items():
        print(hint,"shared n/strict/format",values["total"],values["correct"],values["format_only"])
    return rows,part


def write(path,result):
    score(result)
    with path.open("xb") as f:
        f.write(gzip.compress(json.dumps(result,ensure_ascii=False,separators=(",",":")).encode(),mtime=0))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    sub=parser.add_subparsers(dest="action")
    ref=sub.add_parser("reference")
    ref.add_argument("root",type=Path)
    ref.add_argument("--port",default=18973,type=int)
    train=sub.add_parser("train")
    train.add_argument("train",type=Path)
    train.add_argument("variant",choices=list(HASHES))
    train.add_argument("--seed",default=16459,type=int)
    direct=sub.add_parser("direct")
    direct.add_argument("label")
    direct.add_argument("checkpoint",type=Path)
    for p,d in [(direct,None),(train,0)]:
        p.set_defaults(plain=False)
        p.add_argument("--device",type=int,default=d)
        p.add_argument("--binary",type=Path,default=Path("target/release/examples/neural_dialog"))
    args=parser.parse_args()
    if not args.action:
        score(json.loads(gzip.decompress(args.archive.read_bytes())))
        return
    if args.archive.exists():
        parser.error("use a new archive path")
    cases,sample=panel()
    if args.action=="reference":
        result=engines.reference(args,sample)
        result["panel"]=SMALL
    else:
        if args.action=="train":
            args.label=f"{args.variant}-{args.seed}"
            args.checkpoint,details=fit(args.train,args.variant,recipe(args.seed),args.binary,args.device)
        result=engines.direct(args,cases)
        if args.action=="train":
            result["training"]=details
        result["panel"]=ALL
    write(args.archive,result)


if __name__=="__main__":
    main()
