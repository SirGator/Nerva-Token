"""Independent joint trial of interpreting, retaining and revising four German directives."""

import argparse
from pathlib import Path

import dialog_word_rule_rehearsal as y

x, w, r = y.x, y.w, y.r
SEEDS = range(16968, 16988)
ARMS = {
    "fast-mixed": ("fast", "mixed"),
    "back4-mixed": ("back4", "mixed"),
    "fast-stages": ("fast", "stages"),
    "fast-once": ("fast", "once"),
}
PRIMARY = "fast-mixed"


def batches(seed, plan):
    if plan == "once":
        return y.school.batches(seed, "random")
    return y.batches(seed, plan)


def settings(seed, spec):
    if spec[1] == "once":
        return y.school.settings(seed, (spec[0], "random"))
    return y.settings(seed, spec)


def train(root, binary, jobs, resume=False):
    return x.train_cached(root, binary, jobs, ARMS, SEEDS, settings, batches, resume)


def evaluate(by):
    def joint(arm):
        return [by[seed, arm]["joint"] for seed in SEEDS]

    a = joint(PRIMARY)
    count = sum(a)
    steady = sum(n >= 54 for n in a)
    sequences = sum(by[s, PRIMARY]["sequence", 8, "full"] for s in SEEDS)

    def contrast(name, cut):
        changes = [l - r for l, r in zip(a, joint(name), strict=True)]
        wins = sum(d > 0 for d in changes)
        return sum(changes), wins, sum(d == 0 for d in changes), sum(changes) >= cut and wins >= 14

    return {
        "joint": (count, steady, count >= 1080 and steady >= 14),
        "sequence": (sequences, sequences >= 2304),
        "order": contrast("fast-stages", 216),
        "repetition": contrast("fast-once", 144),
    }


def describe(data):
    by = x.describe(data, ARMS, SEEDS, settings, batches)
    for name in ARMS:
        a = [by[seed, name]["joint"] for seed in SEEDS]
        print("matched", name, *a)
        print("reliable", name, sum(n >= 54 for n in a))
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
