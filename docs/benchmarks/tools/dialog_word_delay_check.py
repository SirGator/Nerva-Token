"""Independent test of a more state-dependent update gate and variable intervals."""

import argparse
from itertools import product
from pathlib import Path

import dialog_word_delay_parameters as study

t, r = study.t, study.r
SEEDS = range(16808, 16828)
CLOCKS = ("spread", "four")
ARMS = {f"{name}-{variant}": t.ARMS[name] for name, variant in product(CLOCKS, ("more", "learn"))}


def train(root, binary, jobs):
    return t.train(root, binary, jobs, arms=ARMS, seeds=SEEDS, design=study.plan)


def joint(by, s, arm, delays, cut="intact"):
    return set.intersection(*(by[s, arm, n, cut] for n in delays))


def paired(a, b):
    if len(a) != len(SEEDS) or len(b) != len(SEEDS):
        raise ValueError("unmatched starts")
    delta = [x - y for x, y in zip(a, b, strict=True)]
    return sum(delta), sum(v > 0 for v in delta)


def verify(data):
    exposure = {}
    for run in data["runs"]:
        seed = run["seed"]
        key = (run["train"], run["plan"], t.budget(ARMS[run["arm"]]))
        if key != exposure.setdefault(seed, key):
            raise ValueError("unmatched data, ordering or timing cost")
    return t.score(data, ARMS, SEEDS, study.plan)


def describe(data):
    by, across = verify(data)
    for arm in ARMS:
        print("verified", arm, "0-8", *across[arm, 8])
        for delays in [range(0, 9, 2), range(1, 9, 2), range(9), (*range(9), 12)]:
            groups = [joint(by, s, arm, delays) for s in SEEDS]
            print(
                "ages",
                arm,
                tuple(delays),
                sum(map(len, groups)),
                sum(sum(a[::-1] in g for a in g) // 2 for g in groups),
            )
        for cut in ("traces", "cells", "empty"):
            print("cut", arm, cut, sum(len(joint(by, s, arm, range(9), cut)) for s in SEEDS))
    a = across["spread-more", 8]
    for base in ("spread-learn", "four-more", "four-learn"):
        diff, wins = paired(a, across[base, 8])
        print("effect", base, diff, wins, diff >= 48 and wins >= 12)
    enough = sum(m >= 6 for m in a)
    print("reliability", sum(a), enough, sum(a) >= 120 and enough >= 16)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=3)
    a = cli.parse_args()
    if a.train:
        if not a.binary or a.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(a.archive, train(a.train, a.binary, a.jobs))
    describe(r.read(a.archive))
