"""Repeat exactly the same German exercises and compare how their order affects learning."""

import argparse
from itertools import product
from pathlib import Path

import dialog_word_rule_lessons as school

x = school.x
s, w, r, SEEDS = school.s, school.w, school.r, school.SEEDS
EPOCHS, scores, vocabulary = x.EPOCHS, x.scores, x.vocabulary
PLANS = ("mixed", "stages", "repeat", "finish")
ARMS = {f"{kind}-{plan}": (kind, plan) for plan, kind in product(PLANS, ("fast", "back4"))}


def schedule(seed, plan, n=s.UPDATES):
    """Two copies each. Identity of a lesson binds texts to grouping in every arm."""
    rows = school.syllabus(seed, "random", n)
    copy = w.arrange(rows, seed, "deutsch/repetition")
    if plan == "mixed":
        return rows + copy
    if plan == "repeat":
        return rows + rows
    if plan == "stages":
        return sorted(rows + copy, key=lambda part: part[1])
    if plan == "finish":
        return rows + sorted(copy, key=lambda part: part[1])
    raise ValueError(plan)


def batches(seed, plan, updates=s.UPDATES):
    original = school.batches(seed, "steps", updates)
    return [original[i] for i, _ in schedule(seed, plan, updates)]


def settings(seed, spec):
    kind, plan = spec
    args = x.settings(seed, (kind, "mix"))
    args[args.index("--turns") + 1] = ",".join(str(n) for _, n in schedule(seed, plan))
    return args


def train(root, binary, jobs, arms=ARMS, seeds=SEEDS):
    return s.train_grid(root, binary, jobs, arms, seeds, settings, batches, x.one)


def describe(data):
    return x.describe(data, ARMS, SEEDS, settings, batches)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", default=3, type=int)
    v = cli.parse_args()
    if v.train:
        if not v.binary or v.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(v.archive, train(v.train, v.binary, v.jobs))
    describe(r.read(v.archive))
