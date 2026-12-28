"""Audit crossed source and weight interventions throughout joint training."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import mean

from direct_local_joint import PREFIX, LOSSES, graph, interval, layout
from direct_local_pairing import collect, read
from direct_local_starts import distribution, OUTPUT

ROOT = Path(__file__).resolve().parents[1] / "direct-local-credit"
TEST = range(16390, 16410)
ARMS = ("joint", "random", "structure", "random-reset", "permuted")
EPOCHS = (64, 80, 96, 128, 160, 192, 224, 256, 384, 512)
CASES = list(product(TEST, (0, 3), ARMS))
TASKS = [(*PREFIX, "onset", "flow", "joint", "credit", *case) for case in CASES]


def check_graph(arm, edges, original):
    base = original["joint"]
    assert {i: e[1:3] for i, e in edges.items()} == {i: e[1:3] for i, e in base.items()}
    if arm in ("structure", "random-reset"):
        assert layout(edges) == layout(original["random" if arm == "random-reset" else "joint"])
        assert all(w == 0 for x, j, p, w in edges.values())
    if arm == "permuted":
        permutation = {}
        for i, (x, j, p, w) in edges.items():
            src = base[i][0]
            assert w == base[i][-1]
            if p == "I":
                assert src != x and permutation.setdefault(src, x) == x
            else:
                assert src == x
        assert permutation and len(permutation) == len(set(permutation.values()))


def measures(row):
    events, losses = distribution(row)
    out = {k: mean(v) for k, v in zip(LOSSES, losses, strict=True)}
    for i, k in enumerate(OUTPUT):
        out[k] = mean(x[i] for x in events)
    out["single"] = sum(x[6] for x in events)
    out["pair"] = sum(x[5] for x in events)
    return out


def audit(rows):
    results = {}
    signs = {s: {} for s in TEST}
    for s, d, arm in CASES:
        if arm == "joint":
            original = {}
        names = ("joint", "block-i") if arm == "joint" else (arm,)
        for n, label in product(EPOCHS, names):
            row = next(rows)
            key = s, d, label, n
            assert key == (int(row["seed"]), int(row["shift"]), row["arm"], int(row["epochs"]))
            assert key not in results
            edges = graph(row, signs[s], width=21, cap=.5 if n == 64 else 1.)
            if n == 64:
                original[label] = edges
                check_graph(label, edges, original)
            else:
                assert layout(edges) == layout(original[label])
            if label == "block-i":
                assert trained == edges
            else:
                trained = edges
            out = measures(row)
            if n == 64 and label in ("structure", "random-reset"):
                assert abs(out["full"] - 4/21**3) < 1e-10
            results[key] = out
    assert next(rows, None) is None
    return results


def report(results):
    def group(a, s, n, k="full"):
        return mean(results[s, d, a, n][k] for d in (0, 3))

    def difference(a, b, criterion, n=256):
        diff = [group(a, s, n) - group(b, s, n) for s in TEST]
        wins = sum(d > 0 for d in diff)
        print(n, a, "-", b, wins, interval(diff, 1),
              mean(diff) >= criterion and wins >= 14)

    arms = (*ARMS, "block-i")
    print("epochs", *arms)
    for n in EPOCHS:
        print(n, *(round(mean(group(a, s, n) for s in TEST), 6) for a in arms))
    for n in (256, 512):
        print("stage arm greedy single and pair probabilities / train losses")
        for a in arms:
            print(n, a, *(sum(2*group(a, s, n, k) for s in TEST) for k in ("single", "pair")),
                  *(round(mean(group(a, s, n, k) for s in TEST), 6) for k in (*OUTPUT, *LOSSES)))
        difference("joint", "random", .1, n)
        difference("structure", "random-reset", .05, n)
        difference("joint", "permuted", .02, n)
        difference("joint", "block-i", .02, n)
        interaction = [group("joint", s, n) - group("structure", s, n)
                       - group("random", s, n) + group("random-reset", s, n) for s in TEST]
        print("interaction", interval(interaction, 1), sum(d > 0 for d in interaction))
    times = {}
    for a in arms:
        times[a] = [next((n for n in EPOCHS if group(a, s, n) >= .5), None) for s in TEST]
        print("first >= .5", a, sorted(Counter(times[a]).items(), key=lambda it: it[0] or 513))
    earlier = sum(x is not None and (y is None or x < y)
                  for x, y in zip(times["joint"], times["random"], strict=True))
    print("earlier", earlier, earlier >= 14)
    print("extended", mean(group("joint", s, 512) for s in TEST) >= .8 and
          all(mean(group("joint", s, 512, k) for s in TEST) >= 8*.95 for k in ("single", "pair")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--report", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    base = args.collect or args.report
    if args.collect:
        collect(base, TASKS, args.jobs)
    report(audit(read(base, TASKS)))
