"""Audit H70-N paired prediction scores and both key positions."""

import argparse
import csv
from fractions import Fraction
from itertools import product
from pathlib import Path
import sys

from h70_novelty_report import COUNTS, HEADER, SUMS, read_design, totals
from h70_plasticity_report import SEEDS, SETS as BEHAVIOR_SETS

SETS = {**BEHAVIOR_SETS, "Cycle": ((8401,), (90,))}
COMPARISONS = ("Key", "First", "Second", "ZeroFirst", "ZeroSecond", "SwapFirst",
               "SwapSecond", "New", "Distractor")
SCORES = ("Error", "Gain", "Extra")


def read(paths):
    rows = read_design(paths, SEEDS, SETS, COMPARISONS, SCORES)
    for (s, f, d, comparison, score), row in rows.items():
        if comparison == "First":
            for other, field in (("New", "right_sum"), ("Distractor", "left_sum")):
                if float(row[field]) != float(rows[s, f, d, other, score][field]):
                    raise ValueError(f"{s} {f} {d} {score}: First and {other} differ in {field}")
    return rows


def passes(rows, seed, group):
    fillers, delays = SETS[group]
    delay = max(delays)

    def rate(comparison):
        counts = totals(rows, (seed,), fillers, delay, comparison, "Gain")
        return Fraction(50 * (2 * counts["wins"] + counts["ties"]), counts["trials"])

    def confirmed(comparison):
        # Compare the sums strictly, with identical trial counts on both sides.
        return sum(Fraction(rows[seed, f, delay, comparison, "Gain"]["right_sum"]) for f in fillers)

    for position in ("First", "Second"):
        normal = rate(position)
        zero = "Zero" + position
        if (normal < 60 or normal - rate(zero) < 5 or rate("Swap" + position) < 60
                or confirmed(position) >= confirmed(zero)):
            return False
    return True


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
    print("set", "delay", "comparison", "score", *COUNTS, *SUMS, sep="\t")
    for group, (fillers, delays) in SETS.items():
        for delay, comparison, score in product(delays, COMPARISONS, SCORES):
            counts = totals(rows, SEEDS, fillers, delay, comparison, score)
            print(group, delay, comparison, score, *counts.values(), sep="\t")
        passing = [s for s in SEEDS if passes(rows, s, group)]
        print(group, max(delays), f"{len(passing)}/{len(SEEDS)}", "pass" if len(passing) >= 8 else "fail",
              *passing, sep="\t", file=sys.stderr)


if __name__ == "__main__":
    main()
