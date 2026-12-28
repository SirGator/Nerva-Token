"""Audit continuous local learning probes, including wrong first choices and ties."""
import argparse
from collections import Counter, defaultdict
from itertools import product
from math import exp, isfinite
from pathlib import Path
from statistics import mean

from direct_local_continuity import target
from direct_local_distribution import nll
from direct_local_pairing import collect, read, winner
from direct_local_switch import FACTOR, PREFIX, SWAPS

ROOT = Path(__file__).resolve().parents[1] / "direct-local-series"
TEST = range(15888, 15908)
ORDER = tuple(map(int, "0010203112132233"))
GAPS = 0, 1, 2, 4, 8, 16
REF = "local", 0, 0
OTHERS = "random", "block-e", "block-i", "core-e", "core-i", "feedback", "zeroed", *SWAPS
ARMS = list(product(("local",), GAPS, (0, 1))) + [(a, 0, 0) for a in OTHERS]


def vector(text):
    v = tuple(map(float, text.split(",")))
    assert len(v) == 5 and all(map(isfinite, v))
    return v


def inspect(r):
    s, d, gap, clear, n, k, color, stop, ticks = (
        int(r[key]) for key in ("seed", "shift", "gap", "clear", "index", "case",
                                   "color", "stop", "ticks"))
    key = (r["arm"], gap, clear), s, d
    assert k == ORDER[n % 16]
    y = target(k, d)[0]
    x = vector(r["logits"])
    assert winner(x) == color
    if color == 5:
        assert stop == 5 and not r["after"]
    else:
        z = vector(r["after"])
        assert winner(z) == stop
    if color == y:
        assert not r["conditional"]
        correct_branch = z
    else:
        assert r["conditional"], "missing conditional second choice"
        correct_branch = vector(r["conditional"])
    tokens = 2 + int(color != 5) + int(stop != 5)
    assert ticks == n*(16+gap) + 4*tokens + gap
    prob = exp(-nll(x, y, FACTOR)-nll(correct_branch, 4, FACTOR))
    assert 0. <= prob <= 1.
    return key, n, (color == y and stop == 4, color == y, stop == 4, prob, stop == 5)


def audit(rows, seeds, arms=ARMS, length=256):
    runs = defaultdict(list)
    for r in rows:
        key, n, score = inspect(r)
        run = runs[key]
        assert n == len(run) and n < length and (not run or not run[-1][-1])
        run.append(score)
    assert set(runs) == set(product(arms, seeds, (0, 1)))
    for run in runs.values():
        assert len(run) == length or run[-1][-1]
    return runs


def summary(runs, seeds, arm, length=256):
    graphs, totals, probability = set(), Counter(), Counter()
    count = correct = color = stop = terminators = 0
    pieces = [0]*4
    for s, d in product(seeds, (0, 1)):
        run = runs[arm, s, d]
        totals[s] += sum(r[0] for r in run)
        probability[s] += sum(r[3] for r in run) / (2 * length)
        count += len(run)
        terminators += run[-1][-1]
        for n, r in enumerate(run):
            correct += r[0]
            color += r[1]
            stop += r[2]
            pieces[4*n//length] += r[0]
    for s in seeds:
        if totals[s] == 2*length:
            graphs.add(s)
    print("/".join(map(str, arm)), len(graphs), correct, color, stop,
          round(mean(probability.values()), 6), count, terminators, pieces)
    return len(graphs), totals, probability


def report(runs, seeds):
    print("arm graphs correct color stop probability observed tied quartiles")
    results = {a:summary(runs, seeds, a) for a in ARMS}
    n, _, p = results[REF]
    print("quality", n >= 16 and n >= results["random", 0, 0][0]+12)
    gains = [p[s] - mean(results[a, 0, 0][2][s] for a in SWAPS) for s in seeds]
    wins = sum(d > 0 for d in gains)
    print("I specificity", round(mean(gains), 6), wins, mean(gains) >= .03 and wins >= 14)
    for gap in GAPS:
        trained, cleared = (results["local", gap, v][1] for v in (0, 1))
        gain = sum(trained.values()) - sum(cleared.values())
        wins = sum(trained[s] > cleared[s] for s in seeds)
        stable = sum(all(sum(r[0] for r in runs[("local", gap, 0), s, d]) >= 244
                         for d in (0, 1)) for s in seeds)
        print("delay", gap, stable, sum(trained.values()) >= 9728 and stable >= 16,
              "trace", gain, wins, gain >= 512 and wins >= 14)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--report", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    base = args.collect or args.report
    commands = [(*PREFIX, "series", s, d) for s, d in product(TEST, (0, 1))]
    if args.collect:
        collect(base, commands, args.jobs)
    report(audit(read(base, commands), TEST), TEST)


if __name__ == "__main__":
    main()
