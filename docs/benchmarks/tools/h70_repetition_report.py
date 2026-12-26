"""Audit H70-L behavior under repeated filler patterns."""

import argparse
import csv
from fractions import Fraction
from itertools import product
from pathlib import Path
import sys

from h70_read_report import read_design
from h70_update_report import COUNTS, DELAYS, HEADER

SEEDS = range(6101, 6111)
SETS = {"R1": range(6201, 6213), "R4": range(6301, 6313), "R16": range(6401, 6413)}
FILLERS = tuple(f for group in SETS.values() for f in group)
GROUPS = {name: tuple(f"{name}-{r}" for r in (1, 2, 3))
          for name in ("Off", "Half", "Agreement", "Depression")}
ARMS = tuple(arm for group in GROUPS.values() for arm in group)


def read(paths):
    # One design checks zero-delay equality across all three sets.
    rows = read_design(paths, {"all": (SEEDS, FILLERS)}, ARMS)
    for key, row in rows.items():
        if row["before_all"] % 4:
            raise ValueError(f"{key}: incomplete four-query group in before_all")
    for seed, arm in product(SEEDS, ARMS):
        for f4, f16 in zip(SETS["R4"], SETS["R16"]):
            a, b = rows[seed, f4, 16, arm], rows[seed, f16, 16, arm]
            if any(a[m] != b[m] for m in COUNTS):
                raise ValueError(f"{seed} {arm}: R4/R16 differ after 16 tokens for {f4}/{f16}")
    return rows


def totals(rows, seeds, pattern, group, delay):
    cells = [rows[s, f, delay, arm] for s, f, arm in product(seeds, SETS[pattern], GROUPS[group])]
    return {m: sum(r[m] for r in cells) for m in COUNTS}


def decisions(rows, seed):
    def rate(pattern, group, delay=64, metric="before_and_after"):
        counts = totals(rows, (seed,), pattern, group, delay)
        return Fraction(100 * counts[metric], counts["trials"])

    def benefit(group):
        repeated = rate("R16", group)
        return (repeated - rate("R16", "Off") >= 5
                and repeated - rate("R16", "Half") >= 2
                and all(rate("R1", group, d) - rate("R1", "Off", d) >= -3 for d in DELAYS)
                and all(rate(p, group, 64, "paired_update") - rate(p, "Off", 64, "paired_update") >= -3
                        for p in ("R1", "R16")))

    return dict(Agreement=benefit("Agreement"), Depression=benefit("Depression"),
                drop=rate("R1", "Off") - rate("R16", "Off") >= 15)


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
    print("set", "arm", "delay", *COUNTS, sep="\t")
    for pattern, group, delay in product(SETS, GROUPS, DELAYS):
        counts = totals(rows, SEEDS, pattern, group, delay)
        print(pattern, group, delay, *(counts[m] for m in COUNTS), sep="\t")
    results = {s: decisions(rows, s) for s in SEEDS}
    for name in results[SEEDS[0]]:
        passing = [s for s in SEEDS if results[s][name]]
        print(name, f"{len(passing)}/{len(SEEDS)}", "pass" if len(passing) >= 8 else "fail",
              *passing, sep="\t", file=sys.stderr)


if __name__ == "__main__":
    main()
