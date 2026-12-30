"""Confirm the paired verb contrast on reserved initializations and letter splits."""

import argparse
from pathlib import Path

import dialog_word_rule_axis as a

x, r = a.x, a.r
SEEDS = range(16988, 17008)
ARMS = {k: v for k, v in a.ARMS.items() if v[1] in ("verb", "both")}
SINGLE = (4, "novel", "all")
ROWS = ("sequence", 8, "full")


def train(root, binary, jobs, resume=False):
    return x.train_cached(root, binary, jobs, ARMS, SEEDS, a.settings, a.batches, resume)


def difference(by, axis, metric, delta, wins):
    changes = [by[s, axis + "-contrast"][metric] - by[s, axis + "-plain"][metric] for s in SEEDS]
    n = sum(v > 0 for v in changes)
    return sum(changes), n, changes.count(0), sum(changes) >= delta and n >= wins


def evaluate(by):
    primary = (
        difference(by, "verb", "joint", 216, 14),
        difference(by, "verb", ROWS, 288, 14),
        difference(by, "verb", SINGLE, -12, 0),
    )
    return {
        "corrections": primary[0],
        "application": primary[1],
        "single": primary[2],
        "primary": (all(d[-1] for d in primary),),
        "alternation": difference(by, "both", ROWS, 576, 14),
    }


def describe(data):
    by = a.describe(data, ARMS, SEEDS)
    for name in ARMS:
        joint = [by[seed, name]["joint"] for seed in SEEDS]
        print("reliable", name, sum(n >= 54 for n in joint), *joint)
    for label, result in evaluate(by).items():
        print(label, *result)
    return by


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--resume-grid", action="store_true")
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", default=3, type=int)
    v = cli.parse_args()
    if v.resume_grid and not v.train:
        cli.error("--resume-grid requires --train")
    if v.train:
        if not v.binary or v.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(v.archive, train(v.train, v.binary, v.jobs, v.resume_grid))
    describe(r.read(v.archive))
