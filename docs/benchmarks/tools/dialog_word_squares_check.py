"""Independent test of retention when two families of word comparisons are revisited."""

import argparse
from pathlib import Path

import dialog_word_acquisition as acquisition
import dialog_word_squares as x

m, r = x.m, x.r
SEEDS = range(16828, 16848)
ARMS = ("late", "stagger", "shuffle")


def train(root, binary, jobs):
    return x.train(root, binary, jobs, arms=ARMS, seeds=SEEDS)


def effect(stagger, late, minimum):
    if len(stagger) != len(SEEDS) or len(late) != len(SEEDS):
        raise ValueError("unmatched starts")
    delta = [a - b for a, b in zip(stagger, late, strict=True)]
    diff, wins = sum(delta), sum(d > 0 for d in delta)
    return diff, wins, delta.count(0), diff >= minimum and wins >= 12


def verify(data):
    if tuple(data["arms"]) != ARMS or tuple(data["seeds"]) != tuple(SEEDS):
        raise ValueError("wrong independent starts or controls")
    rows = m.n.verify_design(data, x.prepare, m.words, set(), full=True)
    by = acquisition.matrix(data)
    for (s, k), stages in rows.items():
        for j, stage in zip(range(1, 5), stages, strict=True):
            obs = by[s, k, j]
            if obs["joint"] != stage[1]["joint"] or len(obs["match"]) != stage[1]["matched"]:
                raise ValueError("inconsistent free generation")
    return by


def describe(data):
    by = verify(data)
    for metric, threshold in (("joint", 96), ("all", 192)):
        counts = {}
        for k in ARMS:
            for j in range(1, 5):
                values = [by[s, k, j][metric] for s in SEEDS]
                totals = [a if metric == "joint" else len(a) for a in values]
                print(metric, k, j, sum(totals), *totals)
                counts[k] = totals
        a = counts["stagger"]
        print("effect", metric, *effect(a, counts["late"], threshold))
        if metric == "joint":
            reliable = sum(y >= 24 for y in a)
            print("reliability", reliable, reliable >= 16)
    m.w.costs(data["runs"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=3)
    v = cli.parse_args()
    if v.train:
        if not v.binary or v.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(v.archive, train(v.train, v.binary, v.jobs))
    describe(r.read(v.archive))
