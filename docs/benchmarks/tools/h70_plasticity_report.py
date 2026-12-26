"""Audit H70-N selective corrections with predictive plasticity."""

import argparse
import csv
from itertools import product
from pathlib import Path
import sys

from h70_correction_report import COUNTS, HEADER, read as read_design, totals

SEEDS = range(8101, 8111)
SETS = {"Immediate": ((0,), (0,)), "Mixed": (range(8201, 8205), (16, 64)),
        "Periodic": (range(8301, 8305), (16, 64))}
ARMS = ("Off", "Shadow", "Predict", "Uniform", "Zero")


def read(paths):
    return read_design(paths, SEEDS, SETS, ARMS)


def passes(rows, seed, group):
    fillers, _ = SETS[group]
    predict, shadow, uniform, zero = (totals(rows, (seed,), fillers, 64, arm)
                                      for arm in ("Predict", "Shadow", "Uniform", "Zero"))
    n = predict["trials"]
    # Each new binding has four queries, but only one trial per presentation.
    return (100 * (predict["selective"] - shadow["selective"]) >= 5 * n
            and all(100 * (predict["selective"] - c["selective"]) >= 2 * n
                    for c in (uniform, zero))
            and all(100 * (predict[m] - shadow[m]) >= -3 * n
                    for m in ("paired_preserved", "confirmed", "ignored"))
            and 100 * (predict["new_all"] - shadow["new_all"]) >= -3 * (n // 4))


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
    print("set", "delay", "arm", *COUNTS, sep="\t")
    for group, (fillers, delays) in SETS.items():
        for delay, arm in product(delays, ARMS):
            counts = totals(rows, SEEDS, fillers, delay, arm)
            print(group, delay, arm, *counts.values(), sep="\t")
        if 64 in delays:
            passing = [s for s in SEEDS if passes(rows, s, group)]
            print(group, 64, f"{len(passing)}/{len(SEEDS)}", "pass" if len(passing) >= 8 else "fail",
                  *passing, sep="\t", file=sys.stderr)


if __name__ == "__main__":
    main()
