"""Audit whether the histories' within-group scores improve actual trajectories."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path

from direct_local_onset import MEASURES, PREFIX, SIZES, audit, graph, interval, summary
from direct_local_pairing import collect, read

ROOT = Path(__file__).resolve().parents[1] / "direct-local-ranking"
TEST = range(16200, 16220)
ARMS = ("pooled", "first", "middle", "first-both", "middle-both", "first-i")
CASES = list(product(TEST, (0, 3), ARMS))
COMMANDS = [(*PREFIX, "onset", "ranking", s, d, arm) for s, d, arm in CASES]


def report(rows):
    data = {}
    counts = {a: Counter() for a in ARMS}
    signs = {s: {} for s in TEST}
    for s, d, arm in CASES:
        row = next(rows)
        key = arm, s, d
        assert key == (row["arm"], int(row["seed"]), int(row["shift"]))
        links = graph(row, signs[s], width=21)
        assert len(links) == 16*21
        data[key] = audit(row, True)
        if arm == "pooled":
            reference = set(u[:3] for u in links.values())
        for i, j, p, w in links.values():
            counts[arm][p] += 1
            counts[arm][p+"+"] += int(w > 0)
            counts[arm][p+"-retained"] += int((i, j, p) in reference)
    assert next(rows, None) is None
    print("arm single pair free given mixed perfect ties quality")
    for a in ARMS:
        summary(data, TEST, a)
        print(a, dict(counts[a]))
    for ref in ("pooled", "middle"):
        passes = True
        for k, size in zip(MEASURES[:4], SIZES):
            effect = [sum(data["first", s, d][k]-data[ref, s, d][k] for d in (0, 3)) for s in TEST]
            wins = sum(d > 0 for d in effect)
            print("first vs", ref, k, sum(effect), wins, interval(effect, 2*size))
            if k == "single":
                passes &= sum(effect) >= 32 and wins >= 14
            else:
                passes &= sum(effect) >= -0.02 * 40 * size
        print("criterion", ref, passes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--report", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.collect:
        collect(args.collect, COMMANDS, args.jobs)
    report(read(args.collect or args.report, COMMANDS))
