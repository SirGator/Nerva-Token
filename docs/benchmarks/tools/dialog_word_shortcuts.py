"""Compare archived answers against all eight projections onto syllable positions.

The signatures never enter training, inference, or scoring of the primary outcomes.
"""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path

import dialog_word_foils as x

PATTERNS = ("-", "1", "2", "12", "3", "13", "23", "123")


def distances(names, y):
    """Hamming errors across the full pair panel for each hypothetical shortcut."""
    if len(set(names)) != len(names) or not names or any(len(k) != 6 for k in names):
        raise ValueError("need distinct three-syllable names")
    same, different = Counter(), Counter()
    for a, c in product(names, repeat=2):
        delta = sum(1 << j for j in x.distance(a, c))
        for animal, value in x.z.CATEGORY.items():
            reply = y[x.h.hint(a, c, animal).prompt]
            same[delta] += reply != value
            different[delta] += reply != x.z.UNKNOWN
    return {
        key: sum((different if delta & mask else same)[delta] for delta in range(8))
        for mask, key in enumerate(PATTERNS)
    }


def describe(data):
    for arm in x.ARMS:
        sig = []
        for seed in x.SEEDS:
            index = (seed - x.SEEDS.start) * len(x.ARMS) + x.ARMS.index(arm)
            run = data["runs"][index]
            assert (run["arm"], run["seed"]) == (arm, seed)
            _, _, code, _ = x.prepare(seed, arm)
            y = x.t.decode(run["observations"][-1], code, x.panel(seed, True), data["engine"], 2)
            dist = distances(x.names(seed), y)
            sig.append(dist)
            print(seed, arm, *dist.values())
        n = 2 * 96**2
        for key in PATTERNS:
            print(
                arm,
                key,
                "exact",
                sum(row[key] == 0 for row in sig),
                "within-18",
                sum(row[key] <= 18 for row in sig),
                "errors",
                sum(row[key] for row in sig),
                "/",
                n * len(sig),
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    args = cli.parse_args()
    describe(x.r.read(args.archive))
