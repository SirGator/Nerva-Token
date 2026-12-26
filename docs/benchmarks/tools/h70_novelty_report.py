"""Audit H70-M paired novelty scores and compare Pattern with Amount."""

import argparse
import csv
from fractions import Fraction
from itertools import product
from math import fsum, isclose, isfinite
from pathlib import Path
import sys

SEEDS = range(7101, 7111)
SETS = {"Immediate": ((0,), (0,)), "Mixed": (range(7201, 7205), (16, 64)),
        "Periodic": (range(7301, 7305), (16, 64))}
COMPARISONS = ("Key", "Correct", "New", "Distractor")
POSITIONS = ("Correct", "Late", "Contrast")
SCORES = ("Raw", "Base", "Amount", "Direction", "NoRefractory", "Pattern", "Released")
COUNTS = ("trials", "wins", "ties")
SUMS = ("left_sum", "right_sum")
HEADER = ("seed", "filler_seed", "delay", "comparison", "score", *COUNTS, *SUMS)


def audit_cell(key, row):
    n, w, t = (row[m] for m in COUNTS)
    if n != 144 or min(w, t) < 0 or w + t > n:
        raise ValueError(f"{key}: invalid paired counts")
    limit = 2048 * .225 if row["score"] in ("Raw", "Base", "Released", "Extra") else 1
    if row["score"] == "Retention":
        limit = 6 * 128 / .02
    left, right = (float(row[m]) for m in SUMS)
    if not all(isfinite(x) and 0 <= x <= n * limit for x in (left, right)):
        raise ValueError(f"{key}: score sum out of bounds")
    if row["comparison"] == "Key" and (
            2 * w + t != n or not isclose(left, right, rel_tol=1e-10, abs_tol=1e-10)):
        raise ValueError(f"{key}: asymmetric Key control")


def read_design(paths, seeds, sets, comparisons, scores):
    rows = {}
    for path in paths:
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream, delimiter="\t")
            if tuple(reader.fieldnames or ()) != HEADER:
                raise ValueError(f"{path}: wrong header")
            for row in reader:
                if None in row or None in row.values():
                    raise ValueError(f"{path}:{reader.line_num}: wrong column count")
                for field in ("seed", "filler_seed", "delay", *COUNTS):
                    row[field] = int(row[field])
                key = tuple(row[m] for m in HEADER[:5])
                if key in rows:
                    raise ValueError(f"{path}: duplicate {key}")
                audit_cell(key, row)
                rows[key] = row
    expected = {key for fillers, delays in sets.values()
                for key in product(seeds, fillers, delays, comparisons, scores)}
    if set(rows) != expected:
        raise ValueError(f"unmatched design cells: {len(expected ^ rows.keys())}")
    return rows


def read(paths, positions=None):
    comparisons = POSITIONS if positions is not None else COMPARISONS
    rows = read_design(paths, SEEDS, SETS, comparisons, SCORES)
    reference = read([positions]) if positions is not None else None
    for (s, f, d, comparison, score), row in rows.items():
        if comparison != "Correct":
            continue
        if reference is not None:
            if row != reference[s, f, d, comparison, score]:
                raise ValueError(f"{s} {f} {d} {score}: Correct differs from reference")
            for field in SUMS:
                mean = (float(row[field]) + float(rows[s, f, d, "Late", score][field])) / 2
                contrast = float(rows[s, f, d, "Contrast", score][field])
                if not isclose(contrast, mean, rel_tol=1e-10, abs_tol=1e-10):
                    raise ValueError(f"{s} {f} {d} {score}: inconsistent Contrast {field}")
        else:
            for other, field in (("New", "right_sum"), ("Distractor", "left_sum")):
                if float(row[field]) != float(rows[s, f, d, other, score][field]):
                    raise ValueError(f"{s} {f} {d} {score}: Correct and {other} differ in {field}")
    return rows


def totals(rows, seeds, fillers, delay, comparison, score):
    cells = [rows[s, f, delay, comparison, score] for s, f in product(seeds, fillers)]
    return {**{m: sum(r[m] for r in cells) for m in COUNTS},
            **{m: fsum(float(r[m]) for r in cells) for m in SUMS}}


def passes(rows, seed, group, comparison):
    fillers, delays = SETS[group]

    def rate(score):
        counts = totals(rows, (seed,), fillers, max(delays), comparison, score)
        return Fraction(50 * (2 * counts["wins"] + counts["ties"]), counts["trials"])

    pattern = rate("Pattern")
    return pattern >= 60 and pattern - rate("Amount") >= 5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--combine", action="store_true")
    parser.add_argument("--positions", type=Path, metavar="ORIGINAL",
                        help="audit exploratory position controls against the original novelty TSV")
    args = parser.parse_args()
    rows = read(args.paths, args.positions)
    if args.combine:
        writer = csv.DictWriter(sys.stdout, fieldnames=HEADER, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows[key] for key in sorted(rows))
        return
    print("set", "delay", "comparison", "score", *COUNTS, *SUMS, sep="\t")
    comparisons = POSITIONS if args.positions is not None else COMPARISONS
    for group, (fillers, delays) in SETS.items():
        for delay, comparison, score in product(delays, comparisons, SCORES):
            counts = totals(rows, SEEDS, fillers, delay, comparison, score)
            print(group, delay, comparison, score, *counts.values(), sep="\t")
        if args.positions is not None:
            continue
        for comparison in COMPARISONS[1:]:
            passing = [s for s in SEEDS if passes(rows, s, group, comparison)]
            print(group, max(delays), comparison, f"{len(passing)}/{len(SEEDS)}",
                  "pass" if len(passing) >= 8 else "fail", *passing, sep="\t", file=sys.stderr)


if __name__ == "__main__":
    main()
