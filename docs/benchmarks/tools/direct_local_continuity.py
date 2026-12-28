"""Recompute the two consecutive free decisions from every unmasked score."""
import argparse
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean

from direct_local_pairing import collect, read, winner
from direct_local_switch import PREFIX

ROOT = Path(__file__).resolve().parents[1] / "direct-local-continuity"
TEST = range(15842, 15862)
ARMS = ("stream", "reset", "gap-1", "gap-6", "gap-24", "gap-96", "clear", "cells", "no-write")


def target(i, d):
    return i//2 ^ (i%2) ^ d, 4


def verify(rows, seeds, arms=ARMS, period=6):
    data, first, after_reset = {}, {}, {}
    for r in rows:
        s, d, i, j = (int(r[k]) for k in ("seed", "shift", "first", "second"))
        arm = r["arm"]
        key = arm, s, d, i, j
        assert key not in data
        choices = tuple(map(int, r["generated"].split(",")))
        logits = tuple(tuple(map(float, xs.split(","))) for xs in r["logits"].split("|"))
        assert all(len(v) == 5 and all(map(isfinite, v)) for v in logits)
        assert tuple(map(winner, logits)) == choices
        tied = 5 in choices
        assert 1 <= len(choices) <= 4 and (len(choices) == 4 or tied)
        assert not tied or choices.index(5) == len(choices)-1
        completed = len(choices) - tied
        gap = int(arm[4:]) if arm.startswith("gap-") else 0
        ticks = period * (2+completed)
        if completed >= 2:
            ticks += period * 2 + gap
            if arm == "reset":
                ticks -= period * 4
        assert int(r["ticks"]) == ticks
        start = s, d, i, arm == "no-write"
        assert first.setdefault(start, logits[:2]) == logits[:2]
        if arm == "reset" and completed >= 2:
            assert after_reset.setdefault((s, d, j, False), logits[2:]) == logits[2:]
        a, b = choices[:2] == target(i, d), choices[2:] == target(j, d)
        data[key] = (a and b, a, b, tied, choices[2:])
    assert set(data) == set(product(arms, seeds, (0, 1), range(4), range(4)))
    assert all(first[k] == v for k, v in after_reset.items())
    return data


def metric(data, seeds, arm):
    groups, successes, responses = {}, [], []
    repeated = changed = 0
    for s in seeds:
        count = 0
        for d, i in product((0, 1), range(4)):
            outputs = set()
            for j in range(4):
                row = data[arm, s, d, i, j]
                successes.append(row[:4])
                if i == j:
                    repeated += row[0]
                else:
                    changed += row[0]
                count += row[0]
                outputs.add(row[4])
            responses.append(len(outputs))
        groups[s] = count
    full = sum(x == 32 for x in groups.values())
    sums = list(map(sum, zip(*successes)))
    assert repeated + changed == sums[0]
    print(arm, full, *sums, repeated, changed, round(mean(responses), 3))
    return full, sums[0], groups


def report(data, seeds):
    print("arm graphs pairs first second ties repeat change mean-different-answers")
    scores = {a: metric(data, seeds, a) for a in ARMS}
    full, pairs, graph = scores["stream"]
    loss = scores["reset"][1] - pairs
    print("continuity", full, loss, full >= 16 and loss <= 32)
    for a in ARMS[2:]:
        gain = scores[a][1] - pairs
        wins = sum(scores[a][2][s] > graph[s] for s in seeds)
        print(a, gain, wins, gain >= 64 and wins >= 14)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--report", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    base = args.collect or args.report
    commands = [(*PREFIX, "continuity", s, d) for s, d in product(TEST, (0, 1))]
    if args.collect:
        collect(base, commands, args.jobs)
    report(verify(read(base, commands), TEST), TEST)


if __name__ == "__main__":
    main()
