"""Recompute exact unmasked sentence probabilities from direct output logits."""
import argparse
from collections import Counter
from itertools import product
from math import exp, fsum, isfinite, log
from pathlib import Path
from statistics import mean

from direct_local_pairing import EXAMPLE, collect, read, winner
from direct_local_transfer import ARMS, SWAPS

ROOT = Path(__file__).resolve().parents[1] / "direct-local-distribution"
DEV = range(15696, 15701)
TEST = range(15701, 15721)
LONG = "0.5/256"
GRID = ("0.5/64", LONG, "1/64", "1/256")
T = (1, .75, .5, .375, .25, .1875, .125, .09375, .0625, .046875, .03125)
COMMAND = (EXAMPLE, "--local-pairing", "transfer")
MODALS = range(16, 20)


def load(path, dev, jobs=None):
    seeds = DEV if dev else TEST
    commands = [(*COMMAND, "distribution", seed, d) for seed, d in product(seeds, (0, 3))]
    if jobs:
        collect(path, commands, jobs)
    arms = GRID if dev else (*GRID, *ARMS[1:])
    data, first = {}, {}
    for r in read(path, commands):
        s, d, i, m = map(int, (r["seed"], r["shift"], r["row"], r["modal"]))
        k = r["arm"], s, d, i, m
        assert k not in data and int(r["target"]) == 8 + (i+d) % 8
        assert r["unseen"] == str(int(m == 16 + (s+i) % 4))
        out = tuple(tuple(map(float, r[key].split(","))) for key in ("first", "second", "third"))
        assert all(len(u) == 21 and all(isfinite(x) for x in u) for u in out)
        assert first.setdefault(k[:-1], out[0]) == out[0]
        data[k] = out
    assert set(data) == set(product(arms, seeds, (0, 3), range(8), MODALS))
    return data


def nll(logits, target, factor):
    high = max(logits)
    return (high-logits[target])/factor + log(fsum(exp((v-high)/factor) for v in logits))


def train_loss(data, arm, factor):
    return mean(nll(out, actual, factor)
                for (a, s, d, i, m), v in data.items() if arm == a and m != 16+(s+i) % 4
                for out, actual in zip(v, (m, 8+(i+d) % 8, 20), strict=True))


def select(data):
    chosen = {}
    for arm in GRID:
        scores = {f: train_loss(data, arm, f) for f in T}
        chosen[arm] = best = min(T, key=scores.get)
        print("selection", arm, best, "NLL native/adjusted", round(scores[1], 6), round(scores[best], 6))
    return chosen


def evaluate(data, k, f):
    """The four possible modal verbs start disjoint paths. Denominators use all 21 cells."""
    _, s, d, i = k
    verb = 8+(i+d) % 8
    test = 16+(s+i) % 4
    full = mass = 0.
    greedy = False
    for m in MODALS:
        a, b, c = data[*k, m]
        p = exp(-nll(a, m, f))
        loss = nll(b, verb, f)
        conditional = exp(-loss - nll(c, 20, f))
        mass += p
        full += p * conditional
        ok = winner(b) == verb and winner(c) == 20
        if winner(a) == m:
            greedy = ok
        if m == test:
            unseen, verb_loss, pair, novel = conditional, loss, ok, p
    assert 0 <= full <= mass <= 1+1e-10
    return full, unseen, verb_loss, mass, novel, pair, greedy


def results(data, selected):
    print("arm factor full unseen verb-NLL modal-mass held-modal-mass pairs/160 greedy-from-noun/320")
    graphs = {}
    for arm in (*GRID, *ARMS[1:]):
        for factor in dict.fromkeys((1, selected.get(arm, selected[LONG]))):
            table = {(s,d,i): evaluate(data, (arm,s,d,i), factor)
                     for s,d,i in product(TEST,(0,3),range(8))}
            graph = {s: mean(table[s,d,i][0] for d,i in product((0,3),range(8))) for s in TEST}
            pairs = sum(all(table[s,d,i][5] for d in (0,3)) for s,i in product(TEST,range(8)))
            greedy = sum(t[6] for t in table.values())
            averages = [mean(seq) for seq in list(zip(*table.values()))[:5]]
            print(arm, factor, *[round(v,6) for v in averages], pairs, greedy)
            graphs[arm, factor] = (graph, *averages[:2])
    f = selected[LONG]
    first = Counter()
    for s, d, i in product(TEST, (0, 3), range(8)):
        choice = winner(data[LONG, s, d, i, 16][0])
        first["premature-verb" if choice == 8+(i+d) % 8 else "modal" if choice in MODALS else "other"] += 1
    print("first choice", dict(first))
    ref, full, held = graphs[LONG,f]
    print("quality", full >= .70 and held >= .80)
    for name, peers, cutoff in [
        ("temperature", graphs[LONG,1][0], .10),
        ("I-source", {s: mean(graphs[a,f][0][s] for a in SWAPS) for s in TEST}, .03)
    ]:
        diff = mean(ref[s]-peers[s] for s in TEST)
        wins = sum(ref[s] > peers[s] for s in TEST)
        print(name, round(diff,6), wins, diff >= cutoff and wins >= 14)
    for key in ("1/64","0.5/64"):
        _, value, unknown = graphs[key,selected[key]]
        print("short", key, value >= max(.70,full-.03) and unknown >= .80)
    return full


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--report", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    base = args.collect or args.report
    jobs = args.jobs if args.collect else None
    selected = select(load(base / "development", True, jobs))
    data = load(base / "confirmation", False, jobs)
    results(data, selected)


if __name__ == "__main__":
    main()
