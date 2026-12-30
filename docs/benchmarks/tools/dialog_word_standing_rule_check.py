"""Independent test of applying one position cue through rule-neutral responses."""

import argparse
from pathlib import Path

import dialog_word_standing_rule as s

r = s.r
SEEDS = range(16928, 16948)
PRIMARY = "growth-distinct-n4"
SINGLE = "growth-distinct-n1"
FIXED = "light-distinct-n4"
REPEAT = "growth-repeat-n4"
STATIC = "no-write-distinct-n4"
ARMS = {k: s.ARMS[k] for k in (PRIMARY, SINGLE, FIXED, REPEAT)}
ARMS[STATIC] = ("no-write", "distinct", 4)


def settings(seed, spec):
    if spec[0] != "no-write":
        return s.settings(seed, spec)
    args = s.settings(seed, ("growth", *spec[1:]))
    args[args.index("--writes") + 1] = "0"
    return args


def train(root, binary, jobs):
    return s.train(root, binary, jobs, arms=ARMS, seeds=SEEDS, design=settings)


def evaluate(by):
    delta = [by[k, PRIMARY]["strict", 15] - by[k, SINGLE]["strict", 15] for k in SEEDS]
    wins = sum(d > 0 for d in delta)
    steady = sum(by[k, PRIMARY]["strict", 15] >= 65 for k in SEEDS)
    transfer = [by[k, PRIMARY]["all", 16] for k in SEEDS]
    high = sum(n >= 116 for n in transfer)
    return {
        "primary": (sum(delta), wins, sum(delta) >= 720 and wins >= 14),
        "reliable": (steady, steady >= 16),
        "transfer": (sum(transfer), high, sum(transfer) >= 2304 and high >= 14),
    }


def describe(data):
    by = s.describe(data, ARMS, SEEDS, settings)
    for k in ARMS:
        for metric in (("strict", 15), ("all", 16)):
            print("starts", k, metric[0], *(by[seed, k][metric] for seed in SEEDS))
    for k, y in evaluate(by).items():
        print(k, *y)
    return by


def verify_repeat(source, audit):
    if source["engine"] != audit["engine"]:
        raise ValueError("unmatched repeat binary")
    reference = {(v["seed"], v["arm"]): v for v in source["runs"]}
    keys = [(seed, k) for seed in (16928, 16943) for k in ARMS]
    for key, v in zip(keys, audit["runs"], strict=True):
        base = reference[key]
        if (
            any(v[f] != base[f] for f in ("arm", "seed", "train", "plan", "settings", "final"))
            or any(
                any(a[f] != b[f] for f in ("outputs", "questions", "sha256"))
                for a, b in zip(v["observations"], base["observations"], strict=True)
            )
            or any(v["sequence"][f] != base["sequence"][f] for f in ("inputs", "records", "sha256"))
        ):
            raise ValueError("repeated graph or output differs")
    print("repeat", len(keys))
    s.w.costs(audit["runs"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--repeat", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=3)
    v = cli.parse_args()
    if v.train:
        if not v.binary or v.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(v.archive, train(v.train, v.binary, v.jobs))
    base = r.read(v.archive)
    if v.repeat:
        verify_repeat(base, r.read(v.repeat))
    describe(base)
