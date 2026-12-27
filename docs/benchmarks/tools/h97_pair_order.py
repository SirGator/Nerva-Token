"""Check the H97 ordering runs against H95 and report the paired comparisons."""

import argparse
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean

import h95_weighting as ref

ARMS = ("Shuffle", "Paired", "Split")
COUNTS = "verb_hits restricted paired preference switched".split()
HEADER = "seed arm phase update train_targets scored_targets nll".split() + COUNTS + ["margin"]
_, CHECKS = ref.schedule(1000, "fast")


def audit(path):
    archive = Path(__file__).resolve().parents[1]
    train, pairs = ref.audit(archive)
    cells, initial = {}, {}
    for row in ref.read(path, HEADER):
        seed, arm = int(row["seed"]), row["arm"]
        point = row["phase"], int(row["update"])
        key = seed, arm, point
        if key in cells or seed not in ref.SEEDS or arm not in ARMS or point not in CHECKS:
            raise ValueError(f"duplicate or unexpected cell {key}")
        hits, restricted, paired, preference, switched = (int(row[k]) for k in COUNTS)
        nll, margin = float(row["nll"]), float(row["margin"])
        if not (int(row["train_targets"]) == point[1] * 88 and int(row["scored_targets"]) == 1408
                and isfinite(nll) and nll >= 0 and isfinite(margin)
                and 0 <= hits <= restricted <= 64
                and max(0, hits-32) <= paired <= hits//2
                and paired <= switched <= 32 and 0 <= preference <= 32):
            raise ValueError(f"inconsistent cell {key}")
        if point[1] == 0:
            metrics = [row[k] for k in HEADER[6:]]
            if initial.setdefault((seed, point), metrics) != metrics:
                raise ValueError(f"different initial model {key}")
        if arm == "Shuffle":
            model = (1000, seed, "fast", 1)
            expected = train[model][point] | pairs[model][point]
            if any(row[k] != str(expected[k]) for k in ["nll", *COUNTS]):
                raise ValueError(f"H95 mismatch {key}")
        cells[key] = row
    if set(cells) != set(product(ref.SEEDS, ARMS, CHECKS)):
        raise ValueError("incomplete H97 schedule")
    return cells


def report(cells):
    print("arm", "phase", "update", "mean_nll", *COUNTS, "mean_margin", sep="\t")
    for arm, point in product(ARMS, sorted(CHECKS, key=lambda p: (p[1], p[0]))):
        rows = [cells[s, arm, point] for s in ref.SEEDS]
        counts = [sum(int(r[c]) for r in rows) for c in COUNTS]
        loss, margin = [mean(float(r[c]) for r in rows) for c in ("nll", "margin")]
        print(arm, *point, f"{loss:.9f}", *counts, f"{margin:.9f}", sep="\t")
    print("seed", "paired_minus_shuffle", "paired_minus_split", sep="\t")
    passed = 0
    for s in ref.SEEDS:
        shuffle, paired, split = (int(cells[s, a, ("test", 1024)]["paired"]) for a in ARMS)
        print(s, paired-shuffle, paired-split, sep="\t")
        passed += paired >= max(shuffle, split) + 4
    print("passing_seeds", passed, "pass" if passed == 3 else "fail", sep="\t")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    report(audit(parser.parse_args().data))
