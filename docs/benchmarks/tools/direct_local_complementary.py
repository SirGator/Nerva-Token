"""Audit complementary recruitment and continuous free choices with mixed delays."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import mean

from direct_local_continuity import target
from direct_local_live import MASK
from direct_local_pairing import collect, read
from direct_local_switch import PREFIX, SWAPS

ROOT = Path(__file__).resolve().parents[1] / "direct-local-complementary"
TEST = range(16006, 16026)
LOCAL = "local-16"
TRAINED = ("single", "plain-4", "local-4", "plain-16", LOCAL)
ARMS = (*TRAINED, "block-e", "block-i", *SWAPS)
GAPS = (0, 1, 2, 4)
COMMANDS = [(*PREFIX, "complementary", s, d) for s,d in product(TEST, range(2))]


def schedule(seed, offset=910000, width=16):
    state = offset + seed
    order = list(range(width)) * (256 // width)
    for n in range(len(order)-1, 0, -1):
        state = (state + 0x9e3779b97f4a7c15) & MASK
        z = (state ^ state >> 30) * 0xbf58476d1ce4e5b9 & MASK
        z = (z ^ z >> 27) * 0x94d049bb133111eb & MASK
        i = (z ^ z >> 31) % (n + 1)
        order[i], order[n] = order[n], order[i]
    return order


def inspect(row, order):
    codes = [int(c,16) for c in row["order"]]
    decisions = row["choices"]
    assert codes and codes == order[:len(codes)]
    assert set(decisions) <= set("012345") and "5" not in decisions[:-1]
    ties = decisions.endswith("5")
    assert len(decisions) in (2*len(codes)-1, 2*len(codes))
    assert ties or len(codes) == 256 and len(decisions) == 512
    ticks = sum(8 + GAPS[i%4] for i in codes) + 4*(len(decisions) - ties)
    assert int(row["ticks"]) == ticks
    out = Counter(ties=int(ties))
    for n, k in enumerate(codes):
        word = decisions[n*2:n*2+2]
        y = str(target(k//4,int(row["shift"]))[0])
        if word == y+"4":
            out[GAPS[k%4]] += 1
            out["correct"] += 1
        elif word[0] == "4":
            out["early"] += 1
        elif word[0] == y:
            out["end"] += 1
        elif word[0] in "01":
            out["opposite"] += 1
        else:
            out["other"] += 1
    return out


def graph(row, polarities, width=5, cap=.5):
    edges, seen = {}, set()
    for item in row["edges"].split(","):
        if not item:
            continue
        slot, x, j, p, w, active = item.split(":")
        slot, x, j, w = int(slot), int(x), int(j), float(w)
        assert slot not in edges and 0 <= slot < 16 * width and slot//16 + width == j
        assert (x, j) not in seen and 2 * width <= x < 256 and 0. <= w <= cap
        assert p in ("E","I") and polarities.setdefault(x,p) == p
        assert active == str(int(row["arm"] != f"block-{p.lower()}"))
        seen.add((x,j))
        edges[slot] = (x,j,p,w)
    assert edges
    return edges


def verify(links):
    for a in TRAINED:
        for i in range(0,80,16):
            assert links[a].get(i, (None,))[0] == links[LOCAL].get(i, (None,))[0]
    interventions(links, LOCAL)


def interventions(links, original_key):
    for a in ("block-e", "block-i", *SWAPS):
        altered, original = links[a], links[original_key]
        assert altered.keys() == original.keys()
        mapping = {}
        for i,(x,j,p,w) in original.items():
            y, post, polarity, weight = altered[i]
            assert (post,polarity,weight) == (j,p,w)
            if p == "I" and a in SWAPS:
                assert x != y and mapping.setdefault(x,y) == y
            else:
                assert x == y
        assert len(set(mapping.values())) == len(mapping)


def report(root):
    rows = read(root, COMMANDS)
    values, links = {}, {}
    for seed in TEST:
        polarities = {}
        order = schedule(seed)
        for d in (0, 1):
            partial = {}
            for a in ARMS:
                r = next(rows)
                assert (int(r["seed"]), int(r["shift"]), r["arm"]) == (seed,d,a)
                values[seed,d,a] = inspect(r,order)
                links[seed,d,a] = partial[a] = graph(r,polarities)
            verify(partial)
    assert next(rows,None) is None
    print("arm hits at 0/1/2/4, ties early opposite end other, contacts live live-I total-I quality")
    totals = {}
    for a in ARMS:
        all_counts = Counter()
        edges = []
        for s in TEST:
            totals[s,a] = sum(values[s,d,a]["correct"] for d in (0,1))
            for d in (0,1):
                all_counts.update(values[s,d,a])
                edges.extend(links[s,d,a].values())
        quality = all_counts["correct"] >= 9728 and min(all_counts[g] for g in GAPS) >= 2432
        print(a, *(all_counts[k] for k in ("correct", *GAPS, "ties", "early", "opposite", "end", "other")),
              len(edges)/40, sum(w>0 for _,_,_,w in edges)/40,
              sum(p=="I" and w>0 for _,_,p,w in edges)/40,
              sum(p=="I" for _,_,p,w in edges)/40, quality)
    for a, controls in ((LOCAL,("plain-16",)), ("local-4",("plain-4",)), (LOCAL,SWAPS)):
        diffs = [totals[s,a] - mean(totals[s,c] for c in controls) for s in TEST]
        wins = sum(d>0 for d in diffs)
        print(a, controls[0], sum(diffs), wins, sum(diffs)>=512 and wins>=14)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--report", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.collect:
        collect(args.collect, COMMANDS, args.jobs)
    report(args.collect or args.report)
