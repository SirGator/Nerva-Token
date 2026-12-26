"""Audit H70-K transfer to unseen periodic fillers in LiveOpen runs."""

import argparse
import csv
from fractions import Fraction
from itertools import product
from pathlib import Path
import sys

from h70_read_report import read_design
from h70_update_report import COUNTS, DELAYS, HEADER

SEEDS = range(2601, 2611)
COHORTS = {"random": (SEEDS, range(2701, 2717)), "periodic": (SEEDS, range(2801, 2805))}
GROUPS = {name: tuple(f"{name}-{r}" for r in (1, 2, 3)) for name in ("Random", "Other", "Seen")}
ARMS = tuple(arm for group in GROUPS.values() for arm in group)


def read(paths):
    # Both cohorts use the same graph seeds. A single design checks equality
    # at zero delay across all twenty fillers, including between cohorts.
    fillers = tuple(f for _, group in COHORTS.values() for f in group)
    rows = read_design(paths, {"all": (SEEDS, fillers)}, ARMS)
    for key, row in rows.items():
        if row["before_all"] % 4:
            raise ValueError(f"{key}: incomplete four-query group in before_all")
    return rows


def totals(rows, seeds, fillers, delay, group):
    cells = [rows[s, f, delay, arm] for s, f, arm in product(seeds, fillers, GROUPS[group])]
    return {m: sum(r[m] for r in cells) for m in COUNTS}


def passes(rows, seed):
    def gain(cohort, delay):
        def rate(group):
            counts = totals(rows, (seed,), COHORTS[cohort][1], delay, group)
            return Fraction(counts["before_and_after"], counts["trials"])
        return 100 * (rate("Other") - rate("Random"))

    return gain("periodic", 64) >= 5 and all(gain("random", d) >= -3 for d in DELAYS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--combine", action="store_true")
    args = parser.parse_args()
    rows = read(args.paths)
    if args.combine:
        writer = csv.DictWriter(sys.stdout, fieldnames=HEADER, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows[key] for key in sorted(rows))
        return
    print("cohort", "delay", "arm", *COUNTS, sep="\t")
    for cohort, (seeds, fillers) in COHORTS.items():
        for delay, group in product(DELAYS, GROUPS):
            counts = totals(rows, seeds, fillers, delay, group)
            print(cohort, delay, group, *(counts[m] for m in COUNTS), sep="\t")
    passing = [s for s in SEEDS if passes(rows, s)]
    print("transfer", f"{len(passing)}/{len(SEEDS)}", "pass" if len(passing) >= 8 else "fail",
          *passing, sep="\t", file=sys.stderr)


if __name__ == "__main__":
    main()
