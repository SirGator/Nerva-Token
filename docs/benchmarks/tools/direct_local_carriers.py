"""Locate loss of mixed color information without fitting a decoder."""
import argparse
import csv
import gzip
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import median
from direct_local_switch import ROOT as ORIGINAL, TEST, PREFIX, read, collect

ROOT = ORIGINAL.parent / "direct-local-carriers"
CHECKS = (0, 16, 64, 256)


def vector(text):
    v = tuple(map(float,text.split(",")))
    assert len(v)==4 and all(map(isfinite,v))
    return v


def mixed(v):
    return (v[0]-v[1]-v[2]+v[3])/4


def split(v):
    diag = v[0],v[3]
    off = v[1],v[2]
    return max(min(diag)-max(off),min(off)-max(diag))


def analyze(rows):
    with gzip.open(ORIGINAL / "results.tsv.gz","rt") as f:
        originals = {(int(r["seed"]),int(r["shift"]),int(r["color"]),int(r["operation"])):
                     tuple(map(float,r["logits"].split(",")))[:2]
                     for r in csv.DictReader(f,delimiter="\t") if r["arm"]=="local"}
    cells, frozen = {}, {}
    for r in rows:
        k = s,d,t = int(r["seed"]), int(r["shift"]), int(r["epoch"])
        j = int(r["source"])
        inp = vector(r["x"])
        weights = tuple(float(r[f"w{idx}"]) for idx in (0,1))
        assert all(w==-1 or 0<=w<=.5 for w in weights)
        scores = float(r["score0"]),float(r["score1"])
        assert all(map(isfinite,scores))
        table = cells.setdefault(k,{})
        assert j not in table
        table[j] = inp, weights, scores
        post = vector(r["log0"]), vector(r["log1"])
        state = (post, float(r["b0"]), float(r["b1"]))
        assert frozen.setdefault(k,state)==state
    assert set(cells)==set(product(TEST,(0,1),CHECKS))
    print("epoch median top-mixed best-split strict-split>1e-5 usable-selected shared equal-set identical-value overlap-top16 same-first median-score-difference median-logit-diff")
    for t in CHECKS:
        results = []
        for s,d in product(TEST,(0,1)):
            k=s,d,t
            table=cells[k]
            assert set(table)==set(range(10,256))
            (log0,log1),b0,b1 = frozen[k]
            if t==256:
                raw = [originals[s,d,i,m] for i,m in product((0,1),(2,3))]
                assert tuple(zip(*raw)) == (log0,log1)
            w = [{j for j,(_,ws,_) in table.items() if ws[idx]>=0} for idx in (0,1)]
            assert all(len(group)<=16 for group in w)
            ranking = [sorted(table,key=lambda j:(-table[j][2][idx],j)) for idx in (0,1)]
            top = [set(arr[:16]) for arr in ranking]
            noise = [abs(a-b) for _,_,(a,b) in table.values()]
            selected = w[0] | w[1]
            best = max(split(x) for x,_,_ in table.values())
            results.append((max(abs(mixed(x)) for x,_,_ in table.values()),
                            best, best>1e-5, any(split(table[j][0])>1e-5 for j in selected),
                            len(w[0]&w[1]),w[0]==w[1],
                            b0==b1 and all(a==b for _,(a,b),_ in table.values()),
                            len(top[0]&top[1]),ranking[0][0]==ranking[1][0],max(noise),
                            max(abs(a-b) for a,b in zip(log0,log1))))
        print(t,*(sum(v) if type(v[0]) is bool else round(median(v),10) for v in zip(*results)))
        print("range max mixed",min(x[0] for x in results),max(x[0] for x in results),
              "strict any",sum(x[1]>0 for x in results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect",type=Path)
    parser.add_argument("--report",type=Path,default=ROOT)
    parser.add_argument("--jobs",type=int,default=4)
    args = parser.parse_args()
    base = args.collect or args.report
    commands = [(*PREFIX,"carriers",s,d) for s,d in product(TEST,(0,1))]
    if args.collect:
        collect(base,commands,args.jobs)
    analyze(read(base,commands))


if __name__=="__main__":
    main()
