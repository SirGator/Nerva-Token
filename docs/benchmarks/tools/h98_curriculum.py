"""Compare the time schedules and check the constant schedule against H95."""
import argparse
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean

import h95_weighting as ref

ARMS = ("Constant", "Early", "Late")
COUNTS = "verb_hits restricted paired preference switched".split()
HEADER = "seed arm phase update train_targets scored_targets nll verb_nll".split() + COUNTS + ["assigned"]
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
        nll, verb = float(row["nll"]), float(row["verb_nll"])
        if not (int(row["train_targets"]) == point[1] * 88 and int(row["scored_targets"]) == 1408
                and isfinite(nll) and isfinite(verb) and 0 <= verb <= 22 * nll + 1e-5
                and 0 <= hits <= restricted <= 64
                and max(0, hits - 32) <= paired <= hits // 2
                and paired <= switched <= 32 and 0 <= preference <= int(row["assigned"]) <= 32):
            raise ValueError(f"inconsistent cell {key}")
        if point[1] == 0:
            metrics = [row[k] for k in HEADER[6:]]
            if initial.setdefault((seed, point), metrics) != metrics:
                raise ValueError(f"different initial model {key}")
        if arm == "Constant":
            model = (1000, seed, "fast", 32)
            expected = train[model][point] | pairs[model][point]
            if any(row[k] != str(expected[k]) for k in ["nll", *COUNTS]):
                raise ValueError(f"H95 mismatch {key}")
        cells[key] = row
    if set(cells) != set(product(ref.SEEDS, ARMS, CHECKS)):
        raise ValueError("incomplete H98 schedule")
    return cells


def report(cells):
    print("arm", "phase", "update", "mean_nll", "mean_verb_nll", *COUNTS, "assigned", sep="\t")
    for arm, point in product(ARMS, sorted(CHECKS, key=lambda p: (p[1], p[0]))):
        rows = [cells[s, arm, point] for s in ref.SEEDS]
        counts = [sum(int(r[c]) for r in rows) for c in [*COUNTS, "assigned"]]
        loss, verb = [mean(float(r[c]) for r in rows) for c in ("nll", "verb_nll")]
        print(arm, *point, f"{loss:.9f}", f"{verb:.9f}", *counts, sep="\t")
    print("seed", "early_minus_constant", "late_minus_constant", sep="\t")
    passed = 0
    for s in ref.SEEDS:
        constant, early, late = (int(cells[s, a, ("test", 1024)]["paired"]) for a in ARMS)
        print(s, early - constant, late - constant, sep="\t")
        passed += early >= constant + 4
    print("passing_seeds", passed, "pass" if passed == 3 else "fail", sep="\t")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    report(audit(parser.parse_args().data))
