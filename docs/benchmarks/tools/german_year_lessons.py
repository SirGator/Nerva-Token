"""Does practice on short dates transfer to unmodified GermanQuAD paragraphs?"""
import argparse
from collections import Counter
import csv
from dataclasses import replace
import json
from pathlib import Path

import dialog_results as audit
import dialog_train as jobs
import dialog_year_copy as copy
import german_year_train as articles
import german_years as years


# Order is part of the treatment. Each input port is fitted to the same full
# training file before the first update, irrespective of the selected plan.
N_SHORT, N_TRAIN = 3520, 421
BRIDGE = N_SHORT + 2*N_TRAIN
END = BRIDGE + N_TRAIN
ORDERS = ("mixed", "staged")
TEXT_SHA = "4721eb4730acbfd06104f7be06faffbe4ff5c3051c410e84686b8873b9f760b1"


def span(item, annotation):
    """One labelled training span in a window of up to 64 chars on each side.

    Exclude other date candidates. No span selection is used for ordinary
    evaluation or generation.
    """
    raw, = annotation["text"]
    start, = annotation["answer_start"]
    start += len(raw) - len(raw.lstrip())
    text = item.context
    left, right = max(0, start-64), min(len(text), start+4+64)
    positions = [m.start() for m in years.YEAR.finditer(text)]
    if raw.strip()!=item.year or start not in positions or text[start:start+4]!=item.year:
        raise ValueError(f"mismatched training annotation in {item.key}")
    for p in positions:
        if p<start:
            left=max(left,p+4)
        if p>start:
            right=min(right,p)
    excerpt = text[left:right].strip()
    if years.YEAR.findall(excerpt)!=[item.year]:
        raise ValueError(f"additional year in excerpt for {item.key}")
    return excerpt


def dataset(root):
    train = years.inventory(root)["train"]
    if years.data.sha(years.training_text(train))!=articles.HASHES[N_TRAIN]:
        raise ValueError("the article control changed")
    if years.data.sha(copy.corpus("mixed"))!=copy.HASHES["mixed"]:
        raise ValueError("the copy control changed")
    offsets={f"year-{i}":a for i,_,_,a in years.data.source(root,"train")}
    rows = [(c.prompt,c.year) for c in copy.examples("mixed")]
    for item in train:
        for text in (f"Das Jahr war {item.year}.",span(item,offsets[item.key])):
            rows.append((replace(item,context=text).case().prompt,item.year))
    rows.extend((r.case().prompt,r.year) for r in train)
    # The same question about 1837 appears twice with different paragraphs.
    # Only its date-only form coincides. Keep the two matching labels.
    if len(rows)!=END or len(set(rows))!=END-1 or len(dict(rows))!=END-1:
        raise ValueError("unexpected duplicates or conflicting targets")
    return rows


def corpus(rows):
    return "".join(f"{years.practice.escape(q)}\t{a}\n" for q,a in rows)


def schedule(order):
    """Same 4,576 updates, 73,160 examples and same multiplicity per row."""
    if order=="staged":
        early = [(0,N_SHORT)]
        middle = [(0,BRIDGE),(N_SHORT,BRIDGE)]
        late = [(0,END),(N_SHORT,END)]
        return [list(early)]*8+[list(middle)]*4+[list(late)]*4
    if order=="mixed":
        half=BRIDGE+N_TRAIN//2
        return [[(0,BRIDGE),(half,END)] if i%2 else [(0,half)] for i in range(16)]
    raise ValueError("unknown plan")


def budget(plan):
    counts=Counter(i for epoch in plan for a,b in epoch for i in range(a,b))
    if (len(plan)!=16 or len(counts)!=END or
            any(counts[i]!=(16 if i<BRIDGE else 8) for i in range(END))):
        raise ValueError("exposure per row changed")
    return sum(counts.values()), sum((sum(b-a for a,b in e)+15)//16 for e in plan)


def recipe(seed):
    settings=articles.recipe(N_TRAIN,128,"adam")
    settings[0]=16
    settings[7]=seed
    return settings+["--lessons","plan.txt"]


def train(args):
    examples = dataset(args.data)
    text = corpus(examples)
    if years.data.sha(text)!=TEXT_SHA:
        raise ValueError("unexpected training rows")
    plan=schedule(args.order)
    budget(plan)
    directory=args.train
    directory.mkdir(parents=True,exist_ok=False)
    (directory/"train.tsv").write_text(text,encoding="utf-8")
    (directory/"plan.txt").write_text(audit.lesson_text(plan,END),encoding="utf-8")
    model=jobs.train(directory,recipe(args.seed),binary=args.binary,device=args.device,checkpoint_every=4)
    with model.with_suffix(".tsv").open() as f:
        curve=list(csv.DictReader(f,delimiter="\t"))
    meta=json.loads(model.with_suffix(".meta").read_text())
    audit.inspect_run(meta,curve,[],examples,[],"practice",lessons=plan)
    return dict(order=args.order,seed=args.seed,metadata=meta,curve=curve)


def report(run):
    order=run["order"]
    plan=schedule(order)
    n,updates=budget(plan)
    m,c=run["metadata"],run["curve"][-1]
    if (m["training_sha256"]!=TEXT_SHA or
            m["settings"]!=list(map(str,recipe(run["seed"]))) or
            years.data.sha(audit.lesson_text(plan,END))!=m["lessons_sha256"] or
            int(c["targets"])!=5*n or int(c["update"])!=updates or c["phase"]!="FineTuning" or
            min(int(c["transitions"]),m["peak_rss_kib"],m["elapsed_s"])<=0):
        raise ValueError("unexpected plan, training data or budget")
    print(order,run["seed"],c["update"],c["transitions"],c["targets"],c["train_nll"],
          c["neurons"],c["edges"],m["elapsed_s"],m["peak_rss_kib"],m["sampled_peak_mib"],
          m["sha256"][:12])


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path)
    cli.add_argument("--train",type=Path)
    cli.add_argument("--data",type=Path)
    cli.add_argument("--order",choices=ORDERS)
    cli.add_argument("--seed",type=int,default=16462)
    cli.add_argument("--device",type=int,default=0)
    cli.add_argument("--binary",type=Path,default=Path("target/release/examples/neural_dialog"))
    args=cli.parse_args()
    if args.train:
        if args.data is None or args.order is None or args.archive.exists() or args.train.exists():
            cli.error("need --data, --order and fresh paths")
        run=train(args)
        report(run)
        with args.archive.open("x") as f:
            print(json.dumps(run,indent=2,sort_keys=True),file=f)
    else:
        report(json.loads(args.archive.read_text()))


if __name__=="__main__":
    main()
