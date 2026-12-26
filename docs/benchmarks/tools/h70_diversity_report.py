"""Audit H70-K and compare filler diversity within each cohort and query boundary."""

import argparse
import csv
from fractions import Fraction
from itertools import product
from pathlib import Path
import sys

from h70_read_report import read_design
from h70_update_report import COUNTS, DELAYS, HEADER

SEEDS = range(2201, 2211)
COHORTS = {"random": (SEEDS, range(2301, 2317)), "periodic": (SEEDS, range(2401, 2405))}
BOUNDARIES = ("Open", "LiveOpen")
GROUPS = {"Legacy": ("Legacy",),
          **{f"D{n}": tuple(f"D{n}-{r}" for r in (1, 2, 3)) for n in (1, 4, 24, 216)}}
ARMS = tuple(f"{b}-{arm}" for b in BOUNDARIES for group in GROUPS.values() for arm in group)


def read(paths):
    rows = read_design(paths, COHORTS, ARMS)
    for key, row in rows.items():
        if row["before_all"] % 4:
            raise ValueError(f"{key}: incomplete four-query group in before_all")
    # read_design already checks every filler within each cohort.
    first, second = (fillers[0] for _, fillers in COHORTS.values())
    for seed, arm in product(SEEDS, ARMS):
        a, b = rows[seed, first, 0, arm], rows[seed, second, 0, arm]
        if any(a[m] != b[m] for m in COUNTS):
            raise ValueError(f"{seed} {arm}: zero-delay counts differ across cohorts")
    return rows


def totals(rows, seeds, fillers, boundary, delay, group):
    cells = [rows[s, f, delay, f"{boundary}-{arm}"]
             for s, f, arm in product(seeds, fillers, GROUPS[group])]
    return {m: sum(r[m] for r in cells) for m in COUNTS}


def decisions(rows, seed, fillers, boundary):
    def gain(control, delay, min_points, metric="before_and_after"):
        def rate(group):
            counts = totals(rows, (seed,), fillers, boundary, delay, group)
            # Legacy has one run per filler, the other groups each have three.
            return Fraction(counts[metric], counts["trials"])
        return 100 * (rate("D216") - rate(control)) >= min_points

    joint = (gain("D4", 64, 5) and gain("D4", 64, -3, "paired_update")
             and all(gain("D4", d, -3) for d in (0, 16)))
    return dict(joint=joint, recall=gain("D4", 64, 10, "before_all"), legacy=gain("Legacy", 64, 5))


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
    print("cohort", "boundary", "delay", "arm", *COUNTS, sep="\t")
    for (cohort, (seeds, fillers)), boundary in product(COHORTS.items(), BOUNDARIES):
        for delay, group in product(DELAYS, GROUPS):
            counts = totals(rows, seeds, fillers, boundary, delay, group)
            print(cohort, boundary, delay, group, *(counts[m] for m in COUNTS), sep="\t")
        results = {s: decisions(rows, s, fillers, boundary) for s in seeds}
        for name in results[seeds[0]]:
            passing = [s for s in seeds if results[s][name]]
            print(cohort, boundary, name, f"{len(passing)}/{len(seeds)}",
                  "pass" if len(passing) >= 8 else "fail", *passing, sep="\t", file=sys.stderr)


if __name__ == "__main__":
    main()
