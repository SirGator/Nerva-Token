"""Separate learned input offsets from the shared update gate and recurrent synapses."""

import argparse
from itertools import product
from pathlib import Path

import dialog_word_kinetics as k
import dialog_word_suffix as tail

m, r = k.m, k.r
CHOICES = ("memory", "bias", "both")
PLANS = ("finish", "short", "default")
ARMS = tuple(f"{plan}-{choice}" for choice, plan in product(CHOICES, PLANS))


def prepare(seed, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    plan, choice = arm.split("-")
    seq, opts, code, indices = (tail if plan == "finish" else k).prepare(seed, plan)
    return seq, opts + ["--shared-input", choice], code, indices


def train(root, binary, jobs, arms=ARMS, seeds=m.z.SEEDS):
    return m.train(root, binary, jobs, tuple(arms), seeds, design=prepare)


def verify(data):
    groups = set(data["arms"])
    if groups != set(ARMS):
        raise ValueError("incomplete input parameter comparison")
    rows = m.n.verify_design(data, prepare, m.words, groups, full=True)
    for seed in data["seeds"]:
        for plan in PLANS:
            source = [
                q for q in data["runs"] if q["seed"] == seed and q["arm"].startswith(plan + "-")
            ]
            if len({q["train"] for q in source}) > 1 or len({q["lexicon"] for q in source}) > 1:
                raise ValueError("unmatched exposure")
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=4)
    args = cli.parse_args()
    if args.train:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        d = train(args.train, args.binary, args.jobs)
        r.write(args.archive, d)
    data = r.read(args.archive)
    checked = verify(data)
    m.describe(data, audit=lambda _: checked)
    for arm in data["arms"]:
        print(
            arm,
            "deviations from initial and bag",
            *(checked[s, arm][-1][1]["suffix_error"] for s in data["seeds"]),
        )
