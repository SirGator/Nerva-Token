"""Independent check on both question positions and all held comparison histories."""

import argparse
from pathlib import Path

import dialog_word_turns as x

r = x.r
SEEDS = range(16888, 16908)
ARMS = {k: v for k, v in x.ARMS.items() if v[0] in ("default", "slow") and v[1] == 1}
FAVORITE = "slow-t1-n2"


def train(root, binary, jobs):
    return x.train(root, binary, jobs, arms=ARMS, seeds=SEEDS)


def compare(rows):
    for k in ARMS:
        print(k, [rows[s, k]["always"] for s in SEEDS])
    for control, threshold, required in (("slow-t1-n1", 72, 14), ("default-t1-n2", 48, 12)):
        delta = [rows[s, FAVORITE]["always"] - rows[s, control]["always"] for s in SEEDS]
        wins = sum(d > 0 for d in delta)
        print(
            control, sum(delta), wins, delta.count(0), sum(delta) >= threshold and wins >= required
        )
    reliable = sum(rows[s, FAVORITE]["always"] >= 6 for s in SEEDS)
    full = sum(
        rows[s, FAVORITE]["both"] == 3456 and rows[s, FAVORITE]["always"] == 12 for s in SEEDS
    )
    print("reliability", reliable, reliable >= 16, "perfect", full)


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
    compare(x.describe(r.read(v.archive), ARMS, SEEDS))
