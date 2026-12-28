"""Spacing of local formation events at fixed exposure and contact budget."""
import argparse
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean, median

from direct_local_distribution import COMMAND, MODALS, evaluate, train_loss
from direct_local_pairing import collect, read, winner
from direct_local_transfer import ARMS, SWAPS

ROOT = Path(__file__).resolve().parents[1] / "direct-local-spacing"
DEV = range(15721, 15726)
TEST = range(15726, 15746)
GRID = tuple(product((1,2,4,8,12,16), ("0.5","1"), ("0","0.1","0.25","0.5")))
REF = (1,"0.5","0.1")
FACTOR = .09375


def tag(setting):
    return "/".join(map(str, setting))


def crossed(selected):
    if selected is None:
        return GRID
    return tuple(dict.fromkeys(product(*zip(REF, selected, strict=True))))


def load(root, choice=None, jobs=None):
    dev = choice is None
    seeds = DEV if dev else TEST
    configs = crossed(choice)
    commands = [(*COMMAND, "spacing", s, d, *setting,
                 "grid" if dev else "controls" if setting == choice else "single")
                for s,d,setting in product(seeds,(0,3),configs)]
    path = root / ("development" if dev else "confirmation")
    if jobs:
        collect(path, commands, jobs)
    arms = [tag(x) for x in configs] + ([] if dev else list(ARMS[1:]))
    data, first, edges = {}, {}, {}
    for r in read(path, commands):
        s, d, i, m = map(int,(r["seed"],r["shift"],r["row"],r["modal"]))
        k = r["arm"], s, d, i, m
        assert k not in data and int(r["target"]) == 8+(i+d) % 8
        assert r["unseen"] == str(int(m==16+(s+i) % 4))
        out = tuple(tuple(map(float, r[key].split(","))) for key in ("first","second","third"))
        assert all(len(u)==21 and all(isfinite(x) for x in u) for u in out)
        assert first.setdefault(k[:-1],out[0]) == out[0]
        counts = e, inh, le, li = tuple(int(r[key]) for key in ("e","i","live_e","live_i"))
        assert edges.setdefault(k[:3],counts) == counts
        assert 0 <= le <= e and 0 <= li <= inh and e+inh<=21*16
        data[k] = out
    assert set(data) == {(a,s,d,i,m) for a,s,d,i,m in product(arms,seeds,(0,3),range(8),MODALS)
                         if not dev or m!=16+(s+i)%4}
    if not dev:
        for s,d in product(TEST,(0,3)):
            counts = e, inh, le, li = edges[tag(choice),s,d]
            assert edges["random",s,d][:2] == (e,inh)
            assert edges["block-i",s,d] == (e,inh,le,0)
            assert edges["block-e",s,d] == (e,inh,0,li)
            assert all(edges[a,s,d]==counts for a in (*SWAPS,"zeroed","no-write"))
    return arms, data, edges


def training(data, arm, seeds):
    full = ends = 0
    for s,d,i in product(seeds,(0,3),range(8)):
        for m in MODALS:
            if m==16+(s+i)%4:
                continue
            a,b,c = data[arm,s,d,i,m]
            correct = winner(b) == 8+(i+d)%8 and winner(c)==20
            ends += correct
            full += correct and winner(a)==m
    return full, ends, train_loss(data, arm, FACTOR)


def select(data, configs=GRID, seeds=DEV):
    scores = {k:training(data,tag(k),seeds) for k in configs}
    limit = 0.95 * len(seeds)*2*24
    accepted = {k for k in configs if scores[k][1]>=limit}

    def rank(k):
        a,b,loss = scores[k]
        return (*((-a,-b) if accepted else (-b,-a)),loss,k[0],float(k[1]),float(k[2]))

    print("setting training-full training-ends NLL")
    for k in sorted(configs,key=rank):
        a,b,loss=scores[k]
        print(tag(k),a,b,round(loss,7))
    choice = min(accepted or configs, key=rank)
    print("selected",tag(choice),flush=True)
    return choice


def results(arms, data, edges, choice, seeds=TEST):
    graph, greedy, pairs, proba = {}, {}, {}, {}
    print("arm P-full P-unseen greedy pairs premature-verb median-live-E/I")
    for a in arms:
        table = {(s,d,i):evaluate(data,(a,s,d,i),FACTOR) for s,d,i in product(seeds,(0,3),range(8))}
        graph[a] = {s: mean(table[s,d,i][0] for d,i in product((0,3),range(8))) for s in seeds}
        greedy[a] = {s:sum(table[s,d,i][6] for d,i in product((0,3),range(8))) for s in seeds}
        pairs[a] = sum(all(table[s,d,i][5] for d in (0,3)) for s,i in product(seeds,range(8)))
        early = sum(winner(data[a,s,d,i,16][0]) == 8+(i+d)%8 for s,d,i in table)
        proba[a] = (mean(graph[a].values()),mean(t[1] for t in table.values()))
        live = [edges[a,s,d][2:] for s,d in product(seeds,(0,3))]
        print(a,*map(lambda x:round(x,6),proba[a]),sum(greedy[a].values()),pairs[a],
              early,*[median(v) for v in zip(*live)])
    arm = tag(choice)
    full, held = proba[arm]
    native = [evaluate(data, (arm,s,d,i), 1.) for s,d,i in product(seeds,(0,3),range(8))]
    print("native probabilities", *(round(mean(xs),6) for xs in list(zip(*native))[:2]))
    print("quality",full>=.70 and held>=.80 and sum(greedy[arm].values())>=256 and pairs[arm]>=128)
    old = tag((1,*choice[1:]))
    if choice[0]!=1:
        diff = [greedy[arm][s]-greedy[old][s] for s in seeds]
        wins = sum(d>0 for d in diff)
        print("spacing gain, wins, pairs delta",sum(diff),wins,pairs[arm]-pairs[old],
              sum(diff)>=32 and wins>=14 and pairs[arm]>=pairs[old])
    delta = [graph[arm][s]-mean(graph[a][s] for a in SWAPS) for s in seeds]
    wins=sum(d>0 for d in delta)
    print("I specificity",round(mean(delta),6),wins,mean(delta)>=.03 and wins>=14)
    return proba,greedy,pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect",type=Path)
    parser.add_argument("--report",type=Path, default=ROOT)
    parser.add_argument("--jobs",type=int, default=4)
    args = parser.parse_args()
    base = args.collect or args.report
    jobs = args.jobs if args.collect else None
    choice = select(load(base,jobs=jobs)[1])
    results(*load(base,choice,jobs),choice)


if __name__=="__main__":
    main()
