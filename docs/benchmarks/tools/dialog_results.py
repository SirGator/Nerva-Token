"""Bundle training costs, curves and all direct-graph answers for offline replay."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

import dialog_position as position
import dialog_practice as practice
from dialog_train import digest, loss_field


def expected(kind):
    if kind=="position":
        for split,k,i,j,wanted,q,a in position.examples():
            if split!="train" or j==(i+2)%len(position.WORDS):
                yield dict(split=split,template=k,i=i,j=j,wanted=wanted,prompt=q,target=a)
    elif kind=="practice":
        for group,split,q,a in practice.development():
            yield dict(group=group,split=split,prompt=q,target=a)
    else:
        raise ValueError(f"unknown dataset {kind}")


def training(kind):
    if kind=="position":
        return [(q,a) for s,_,_,_,_,q,a in position.examples() if s=="train"]
    if kind=="practice":
        return [(q,a) for _,s,q,a in practice.inventory() if s=="train"]
    raise ValueError(f"unknown dataset {kind}")


def lesson_text(lessons,n):
    if (not lessons or not all(lessons) or any(not 0<=a<b<=n for e in lessons for a,b in e)
            or len({i for e in lessons for a,b in e for i in range(a,b)})!=n):
        raise ValueError("invalid or incomplete lesson plan")
    return "".join(" ".join(f"{a}..{b}" for a,b in epoch)+"\n" for epoch in lessons)


def inspect_run(meta, log, rows, dataset, expected_rows, kind,*,lessons=None):
    epochs,batch=map(int,meta["settings"][:2])
    scheduled="--lessons" in meta["settings"]
    if scheduled!=(lessons is not None):
        raise ValueError("need matching lesson plan")
    if scheduled:
        if (len(lessons)!=epochs or meta["lessons_sha256"]!=hashlib.sha256(
                lesson_text(lessons,len(dataset)).encode()).hexdigest()):
            raise ValueError("lesson plan changed")
        updates=sum(math.ceil(sum(b-a for a,b in epoch)/batch) for epoch in lessons)
    else:
        updates=epochs*math.ceil(len(dataset)/batch)
    content="".join(f"{practice.escape(q)}\t{practice.escape(a)}\n" for q,a in dataset)
    if hashlib.sha256(content.encode()).hexdigest()!=meta["training_sha256"]:
        raise ValueError("unmatched training file")
    if min(meta[key] for key in ["bytes","peak_rss_kib","cpu_s","elapsed_s"])<=0:
        raise ValueError("invalid cost")
    field=loss_field(meta["settings"])
    previous_targets=0
    previous,final_structure=0,None
    for row in log:
        step=int(row["update"])
        phase="Development" if step<=updates//4 else "Consolidation" if step<=updates//2 else "FineTuning"
        if field=="train_objective":
            w=int(meta["settings"][meta["settings"].index("--contrast-prefix")+2])
            delta=int(row["targets"])-previous_targets
            bonus=int(row["interval_mass"])-delta
            if (delta<=0 or w<=0 or bonus<0 or bonus%w or bonus//w>delta//2):
                raise ValueError("invalid paired supervision mass")
            previous_targets=int(row["targets"])
        if not (previous<step<=updates and row["phase"]==phase
                and math.isfinite(float(row[field])) and float(row[field])>=0
                and 0<int(row["targets"])<=int(row["transitions"])):
            raise ValueError("invalid trajectory")
        structure=tuple(int(row[k]) for k in ("neurons","edges","born","relays","formed","pruned","retired"))
        if step==updates//2:
            final_structure=structure
        elif step>updates//2 and final_structure!=structure:
            raise ValueError("structural change during fine-tuning")
        previous=step
    if previous!=updates or int(log[-1]["epoch"])!=epochs:
        raise ValueError("missing final update")
    limit=8 if kind=="position" else 32
    for row,ref in zip(rows,expected_rows,strict=True):
        if any(row[k]!=v for k,v in ref.items()):
            raise ValueError("unexpected question, answer key or split")
        if (row["stop"] not in ("stop","length","invalid")
                or not 1<=row["tokens" if kind=="position" else "count"]<=limit
                or row["correct"] is not (row["stop"]=="stop" and row["text"]==row["target"])):
            raise ValueError("incorrect answer record")


def summarize(rows,kind):
    if kind=="practice":
        practice.report(rows)
        return
    results=[]
    for group in ("train","pair","language"):
        answers=[r for r in rows if r["split"]==group]
        pairs=zip(answers[::2],answers[1::2],strict=True)
        results.extend([sum(r["correct"] for r in answers),sum(a["correct"] and b["correct"] for a,b in pairs)])
    print(*results, "pair by template", *[sum(r["correct"] for r in rows if r["split"]=="pair" and
             r["template"]==i and r["wanted"]==j) for i in range(4) for j in range(2)])


def export(kind, directory, path):
    results=[]
    for meta in sorted(directory.glob("*.meta")):
        data=json.loads(meta.read_text())
        if digest(meta.with_suffix(".nvt"))!=data["sha256"]:
            raise ValueError("model digest changed")
        with meta.with_suffix(".tsv").open() as f:
            log=list(csv.DictReader(f,delimiter="\t"))
        answers=json.loads(meta.with_suffix(".json").read_text())
        results.append(dict(metadata=data,curve=log,answers=answers))
    package=dict(kind=kind,results=results)
    report(package)
    with path.open("xb") as f:
        f.write(gzip.compress(json.dumps(package,ensure_ascii=False,separators=(",",":")).encode(),mtime=0))


def report(package):
    kind=package["kind"]
    dataset=training(kind)
    keys=list(expected(kind))
    runs=package["results"]
    if not runs or len(set(tuple(r["metadata"]["settings"]) for r in runs))!=len(runs):
        raise ValueError("missing or duplicate run")
    for result in runs:
        meta,log,rows=result["metadata"],result["curve"],result["answers"]
        inspect_run(meta,log,rows,dataset,keys,kind)
        print(*meta["settings"], "loss", log[-1][loss_field(meta["settings"])], end=" ")
        summarize(rows,kind)
    meta=[r["metadata"] for r in runs]
    print("seconds",sum(r["elapsed_s"] for r in meta),"max RSS KiB",max(r["peak_rss_kib"] for r in meta),
           "sampled MiB",max(r["sampled_peak_mib"] or 0 for r in meta),"runs",len(meta))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path)
    cli.add_argument("--collect",type=Path)
    cli.add_argument("--kind",choices=["position","practice"])
    args=cli.parse_args()
    if args.collect:
        export(args.kind,args.collect,args.archive)
    else:
        report(json.loads(gzip.decompress(args.archive.read_bytes())))
