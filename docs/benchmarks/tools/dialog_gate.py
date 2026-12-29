"""Run or audit the matched study in dialog-gate-protocol.md."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import math

import dialog_fields
import dialog_practice as practice
import dialog_results as audit
import dialog_train as jobs


def settings(seed, gate):
    base = [12,16,512,160,40,3,0.008,seed,"plastic","--initial-memory",0.65]
    return base if not gate else base + ["--cell-gate",*gate]


def plans(confirm):
    if not confirm:
        for gate in [None,(0,0,0),(-1,4,-0.5),(0,8,-2),(3,-4,0.5)]:
            yield settings(16452,gate)
        return
    for seed in range(16453,16459):
        pair = [None,(-1,4,-0.5)]
        for gate in (pair if seed%2 else reversed(pair)):
            yield settings(seed,gate)


def run(directory,binary,archive,confirm,device=0):
    practice.write(directory)
    for recipe in plans(confirm):
        checkpoint = jobs.train(directory,recipe,binary=binary,device=device)
        rows = practice.run(checkpoint,binary,device)
        practice.report(rows)
        with checkpoint.with_suffix(".json").open("x",encoding="utf-8") as fd:
            print(json.dumps(rows,ensure_ascii=False),file=fd)
    audit.export("practice",directory,archive)


def metrics(rows):
    by_split = Counter(r["split"] for r in rows if r["correct"])
    def right(s,g):
        return sum(r["correct"] for r in rows if r["split"]==s and r["group"]==g)
    return (right("pair","expression"),right("language","expression"),
            by_split["pair"],by_split["language"],right("pair","json"),
            right("pair","change"),sum(r["stop"]!="stop" for r in rows if r["split"]!="train"))


def summarize(archive,confirm):
    doc=json.loads(gzip.decompress(archive.read_bytes()))
    if doc["kind"]!="practice":
        raise ValueError("unexpected data")
    audit.report(doc)
    runs = {tuple(r["metadata"]["settings"]):r for r in doc["results"]}
    ordered = [tuple(map(str,p)) for p in plans(confirm)]
    if set(ordered)!=runs.keys() or len({r["metadata"]["engine_sha256"] for r in runs.values()})!=1:
        raise ValueError("unexpected experiment plan or changed engine")
    costs=[[],[]]
    scores=[[],[]]
    print("seed gate0 gate_final expr_comb expr_words comb words JSON change incomplete seconds")
    for recipe in ordered:
        run=runs[recipe]
        m=run["metadata"]
        curve=run["curve"]
        gate=recipe[12:]
        fields=("gate_recurrent","gate_input","gate_bias")
        for stage in curve:
            if bool(gate) != all(k in stage for k in fields) or (
                    gate and not all(math.isfinite(float(stage[k])) for k in fields)):
                raise ValueError("unexpected or nonfinite gate values")
        last=curve[-1]
        if (int(last["transitions"]),int(last["targets"])) != (951144,255000):
            raise ValueError("unexpected training budget")
        coeffs=tuple(round(float(last[k]),4) for k in fields) if gate else ()
        values=metrics(run["answers"])
        print(recipe[7], gate,coeffs,*values,round(m["elapsed_s"],2))
        print("fields",dialog_fields.fields(run["answers"],"pair"))
        scores[int(bool(gate))].append((recipe[7],values))
        costs[int(bool(gate))].append(m["elapsed_s"])
    for group in range(2):
        print("gate",bool(group),"sum",*[sum(column) for column in zip(*(v for _,v in scores[group]))],
              "seconds",round(sum(costs[group]),2))
    if confirm:
        pairs=list(zip(*scores,strict=True))
        if not all(a==b for (a,_),(b,_) in pairs):
            raise ValueError("unmatched seeds")
        difference=[b[0]-a[0] for (_,a),(_,b) in pairs]
        primary=min(difference)>0 and sum(difference)>=60
        transfer=sum(b[1] for _,(_,b) in pairs)>=108
        print("gains",*difference,"primary",primary,"wording",transfer)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path)
    cli.add_argument("--confirm",action="store_true",help="six additional paired seeds")
    cli.add_argument("--train",type=Path,help="new directory, fresh runs only")
    cli.add_argument("--device",type=int,default=0)
    cli.add_argument("--binary",type=Path,default=Path("target/release/examples/neural_dialog"))
    args=cli.parse_args()
    if args.train:
        if args.archive.exists():
            cli.error("archive already exists")
        run(args.train,args.binary,args.archive,args.confirm,args.device)
    summarize(args.archive,args.confirm)
