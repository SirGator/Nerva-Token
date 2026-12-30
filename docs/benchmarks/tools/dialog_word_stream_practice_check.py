"""Independent comparison of lesson order in free 32-round sequences."""

import argparse
from pathlib import Path

import dialog_word_stream_practice as t

r = t.r
SEEDS = range(16908, 16928)
PRIMARY = "growth-switch-n8"
NEAR = "growth-near-n8"
MIX = "growth-mixed-n8"
ARMS = {
    k: (t.ARMS[k] if k != MIX else ("growth", "mixed", 8))
    for k in (PRIMARY, "growth-switch-n2", "light-switch-n8", NEAR, MIX)
}


def batches(seed, name):
    if name == "mixed":
        return t.w.arrange(t.batches(seed, "switch"), seed, "timing-interleaved")
    return t.batches(seed, name)


def train(root, binary, jobs):
    return t.train(root, binary, jobs, arms=ARMS, seeds=SEEDS, series=batches)


def contrast(values, reference, margin):
    if len(values) != len(SEEDS) or len(reference) != len(SEEDS):
        raise ValueError("unpaired graph starts")
    delta = [a - b for a, b in zip(values, reference, strict=True)]
    wins = sum(d > 0 for d in delta)
    return sum(delta), wins, delta.count(0), sum(delta) >= margin and wins >= 14


def describe(data):
    short, long = t.describe(data, ARMS, SEEDS, batches)
    complete = {k: [long[s, k, 0]["complete", 32] for s in SEEDS] for k in ARMS}
    for k in (NEAR, MIX, "light-switch-n8", "growth-switch-n2"):
        diff, wins, ties, passed = contrast(
            complete[PRIMARY], complete[k], 1152 if k == NEAR else 576
        )
        print("delta", k, diff, wins, ties, passed if k in (NEAR, MIX) else "exploratory")
    reliable = sum(n >= 230 for n in complete[PRIMARY])
    print("reliability", reliable, reliable >= 16)
    return short, long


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
