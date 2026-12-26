"""Audit exploratory H70-N interventions on the stored prediction coefficients."""

import argparse
import csv
from itertools import product
from pathlib import Path
import sys

import h70_prediction_report as prediction
from h70_novelty_report import COUNTS, HEADER, SUMS, read_design, totals
from h70_plasticity_report import SEEDS, SETS

REFERENCE = Path(__file__).resolve().parents[1] / "h70-prediction.tsv"
COMPARISONS = ("First", "Second", "RestoreFirst", "RestoreSecond", "ResetFirst", "ResetSecond")
SCORES = (*prediction.SCORES, "Retention")


def read(paths, reference=REFERENCE):
    rows = read_design(paths, SEEDS, SETS, COMPARISONS, SCORES)
    original = prediction.read([reference])
    for key, row in rows.items():
        s, f, d, comparison, score = key
        position = comparison.removeprefix("Restore").removeprefix("Reset")
        reset = comparison.startswith("Reset")
        if score != "Retention":
            if comparison == position or (d == 0 and not reset):
                if dict(row, comparison=position) != original[s, f, d, position, score]:
                    raise ValueError(f"{key}: differs from prediction reference")
            continue
        left, right = (float(row[m]) for m in SUMS)
        if right <= 0 or left > right or row["wins"] != 0:
            raise ValueError(f"{key}: invalid Retention")
        if row["right_sum"] != rows[s, 0, 0, position, score]["right_sum"]:
            raise ValueError(f"{key}: initial coefficient sum differs")
        if reset:
            if left != 0 or row["ties"] != 0:
                raise ValueError(f"{key}: incomplete reset")
        elif d == 0 or comparison.startswith("Restore"):
            if left != right or row["ties"] != row["trials"]:
                raise ValueError(f"{key}: initial coefficients not preserved")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--combine", action="store_true")
    args = parser.parse_args()
    rows = read(args.paths, args.reference)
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


if __name__ == "__main__":
    main()
