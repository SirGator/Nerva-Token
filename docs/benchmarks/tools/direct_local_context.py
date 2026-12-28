"""Reproduce the history and pause study with the same mixed free streams."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import mean

from direct_local_complementary import GAPS, SWAPS, PREFIX, inspect, schedule, graph
from direct_local_pairing import collect, read

ROOT = Path(__file__).resolve().parents[1] / "direct-local-context"
DEV = range(16026, 16032)
TEST = range(16032, 16052)
CELLS = ("60/50", "75/30", "75/50", "90/30")
ONSET = ("reset", "carry")
TIMING = ("all", "rotate", "cue")
GRID = ["-".join(parts) for parts in product(CELLS, ONSET, TIMING, ("signed",))]
OLD = "60/50-reset-all-old"
CONTROLS = ("clear", "block-e", "block-i", *SWAPS)


def commands(profiles, seeds, choice=None):
    return [(*PREFIX, "context", s, d, p, *(("controls",) if p == choice else ()))
            for p, s, d in product(profiles, seeds, (0, 1))]


def load(root, run, profiles, seeds, jobs, choice=None):
    from direct_local_complementary import interventions
    tasks = commands(profiles,seeds,choice)
    if run:
        collect(root,tasks,jobs)
    rows = read(root,tasks)
    stats = {}
    signs = {s:{} for s in seeds}
    for plan,s,d in product(profiles,seeds,range(2)):
        arms = (plan,*CONTROLS) if plan==choice else (plan,)
        order = schedule(s)
        links = {}
        for arm in arms:
            r = next(rows)
            key = arm,s,d
            assert key == (r["arm"],int(r["seed"]),int(r["shift"])) and key not in stats
            stats[key] = inspect(r,order)
            links[arm] = graph(r,signs[s])
        if plan == choice:
            assert links[choice] == links["clear"]
            interventions(links,choice)
    assert next(rows,None) is None
    return stats


def summary(data, seeds, name):
    total = Counter()
    complete = 0
    for s in seeds:
        pair = data[name,s,0] + data[name,s,1]
        complete += pair["correct"] == 512
        total.update(pair)
    least = min(total[g] for g in GAPS)
    quality = total["correct"] >= .95*len(seeds)*512 and least >= .95*len(seeds)*128
    print(name, complete, *(total[k] for k in ("correct",*GAPS,"early","opposite","end","other","ties")),
          quality)
    return least, total["correct"], complete


def selection(root, run, jobs):
    data = load(root/"screen",run,GRID,DEV,jobs)
    def score(p):
        cell, mode, gap, _ = p.split("-")
        inp, inner = map(int, cell.split("/"))
        return (*summary(data,DEV,p), gap != "cue", gap != "all", mode == "carry",
                -inp,-inner)
    scores = {p:score(p) for p in GRID}
    selected = max(GRID,key=scores.get)
    independent = max((p for p in GRID if "-cue-" not in p),key=scores.get)
    print("chosen", selected, independent, flush=True)
    return selected, independent


def compare(data, name, refs):
    def hits(a,s,k):
        return data[a,s,0][k]+data[a,s,1][k]
    diff = [hits(name,s,"correct") - mean(hits(r,s,"correct") for r in refs) for s in TEST]
    wins = sum(d>0 for d in diff)
    stops = sum(hits(name,s,"early") for s in TEST)
    old = sum(mean(hits(r,s,"early") for r in refs) for s in TEST)
    print(name, "vs", refs[0], sum(diff), wins, sum(diff)>=512 and wins>=14,
          "early", stops,old, stops*2<=old)


def test(root,run,choice,independent,jobs):
    cell, _, gap, _ = choice.split("-")
    profiles = list(dict.fromkeys([choice, *(p for p in GRID if p.startswith(cell+"-")),
                                   choice.replace("signed","old"), cell+"-reset-all-old", OLD,
                                   independent]))
    data = load(root/"test",run,profiles,TEST,jobs,choice)
    for p in [*profiles,*CONTROLS]:
        summary(data,TEST,p)
    compare(data,cell+"-carry-"+gap+"-signed",[cell+"-reset-"+gap+"-signed"])
    for refs in ([OLD], ["clear"], SWAPS):
        compare(data,choice,refs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--report", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    base = args.collect or args.report
    pick, other = selection(base,args.collect,args.jobs)
    test(base,args.collect,pick,other,args.jobs)
