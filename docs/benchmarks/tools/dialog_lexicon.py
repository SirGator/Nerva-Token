"""Train both name curricula with exactly the same lexicalized direct ports."""
import argparse
import csv
import gzip
import json
from pathlib import Path
from string import ascii_lowercase

import dialog_coverage as coverage
import dialog_identifier_runs as base

LEXICON = "9d2a07446bd94011d534458376aa22dbc3e111d7dfcb3005e93f5b86ba8816a9"
PORTS = "3110972e710d344d1bb39d415ab65e346c27a9e35e480b783055ccadbf6534a7"
SINGLE = {"an", "da", "de", "du"}
COUNTS = {"twin": (322392, 53452), "pair": (322542, 53527)}


def selection():
    rows = [base.corpus(v).splitlines() for v in ("twin", "pair")]
    ids = [i for i,(a,b) in enumerate(zip(*rows,strict=True)) if a == b]
    text = "".join(f"{i}\n" for i in ids)
    if len(ids) != 5376 or base.p.sha(text) != LEXICON:
        raise ValueError("unmatched lexicon sources")
    return text


def inventory(binary, file, variant):
    names = sorted({q.name for q in base.task.panel()})
    ports, encoded = coverage.read(binary, file, 256, names, lexicon="words.txt")
    digest = base.p.sha("".join(f"{i}\t{r.text.hex()}\n" for i,r in enumerate(ports)))
    counts = sum(r.prompt+r.answer for r in ports)-8064, sum(r.answer for r in ports)
    if (digest != PORTS or len(ports)!=514 or counts != COUNTS[variant]
            or any(ports[ord(t)+2].answer == 0 for t in ascii_lowercase)
            or {n for n in names if len(encoded[n]) == 1} != SINGLE
            or any(encoded[n] != [ord(c)+2 for c in n] for n in names if n not in SINGLE)):
        raise ValueError("wrong vocabulary, coverage or training budget")
    return digest


CELLS = ("base", "memory", "gate", "both")


def recipe(seed, ticks=3, cells="base"):
    if ticks not in (2,3):
        raise ValueError("unexpected stimulus duration")
    if cells not in CELLS:
        raise ValueError("unexpected cell initialization")
    settings = base.recipe(seed)
    if cells in ("memory", "both"):
        settings[settings.index("--initial-memory")+1] = 0.3
    if cells in ("gate", "both"):
        i = settings.index("--cell-gate")+1
        settings[i:i+3] = [-4, 8, -0.5]
    settings[5] = ticks
    settings[2] = 256
    return settings + ["--lexicon", "words.txt", "--cuda-interleave"]


def fit(args):
    directory = args.train
    directory.mkdir(parents=True,exist_ok=False)
    (directory/"train.tsv").write_text(base.corpus(args.variant), encoding="utf-8")
    (directory/"words.txt").write_text(selection(), encoding="ascii")
    ports = inventory(args.binary,directory/"train.tsv",args.variant)
    args.label=f"lexicon-{args.variant}-{args.seed}-t{args.ticks}"
    if args.cells!="base":
        args.label+="-"+args.cells
    args.checkpoint=base.jobs.train(directory,recipe(args.seed,args.ticks,args.cells),binary=args.binary,device=args.device,checkpoint_every=6)
    with args.checkpoint.with_suffix(".tsv").open() as f:
        curve=list(csv.DictReader(f,delimiter="\t"))
    meta=json.loads(args.checkpoint.with_suffix(".meta").read_text())
    out=base.engines.direct(args,base.prompts())
    out["panel"]=[base.w.base.ALL,base.w.PANEL,base.PANEL]
    out["lexicon"]=dict(variant=args.variant,seed=args.seed,ticks=args.ticks,cells=args.cells,metadata=meta,curve=curve,ports=ports)
    return out


def score(result):
    run=result["lexicon"]
    m,c=run["metadata"],run["curve"][-1]
    text=base.corpus(run["variant"])
    t,a=COUNTS[run["variant"]]
    if (m["lexicon_sha256"]!=base.p.sha(selection()) or m["sha256"]!=result["sha256"]
            or m["engine_sha256"]!=result["engine_sha256"] or run["ports"]!=PORTS
            or m["settings"]!=list(map(str,recipe(run["seed"],run.get("ticks",3),run.get("cells","base"))))
            or int(c["transitions"])!=t*18 or int(c["targets"])!=a*18):
        raise ValueError("training or evaluation mismatch")
    pairs=[tuple(s.split("\t")) for s in text.splitlines()]
    base.audit.inspect_run(m,run["curve"],[],pairs,[],"practice")
    print("train",run["variant"],run["seed"],c["update"],c["transitions"],c["targets"],c["train_nll"],
          c["neurons"],c["edges"],m["elapsed_s"],m["peak_rss_kib"],m["sampled_peak_mib"])
    total=base.score(result)
    rows=result["records"][len(base.w.prompts()):]
    separate=[]
    for q,r in zip(base.task.panel(),rows,strict=True):
        if q.name not in SINGLE and q.name[::-1] not in SINGLE:
            separate.append(base.p.grade(q,r))
    if len(separate)!=448:
        raise ValueError("wrong number of unmerged pairs")
    complete=sum(a["correct"]*b["correct"] for a,b in zip(separate[::2],separate[1::2],strict=True))
    print("unmerged",sum(x["correct"] for x in separate),complete)
    return total,complete


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path)
    cli.add_argument("--train",type=Path)
    cli.add_argument("--variant",choices=base.task.VARIANTS)
    cli.add_argument("--seed",type=int,default=16464)
    cli.add_argument("--device",type=int,default=0)
    cli.add_argument("--ticks",type=int,choices=(2,3),default=3)
    cli.add_argument("--cells",choices=CELLS,default="base")
    cli.add_argument("--binary",type=Path,default=Path("target/release/examples/neural_dialog"))
    cli.set_defaults(plain=False)
    args=cli.parse_args()
    if args.train:
        if not args.variant or args.archive.exists():
            cli.error("specify --variant and a fresh destination")
        result=fit(args)
        score(result)
        with args.archive.open("xb") as f:
            data=json.dumps(result,ensure_ascii=False,separators=(",",":")).encode()
            f.write(gzip.compress(data,mtime=0))
    else:
        score(json.loads(gzip.decompress(args.archive.read_bytes())))
