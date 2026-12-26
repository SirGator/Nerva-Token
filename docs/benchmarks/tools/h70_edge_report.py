"""Audit H70-B measurements and apply the prospective criteria per model seed."""

import argparse
import csv
from itertools import product
from pathlib import Path
from statistics import mean
import sys

SEEDS = (601, 607, 613, 617, 619, 631, 641, 643, 647, 653)
DELAYS = (0, 16, 64, 256, 1024)
SCALES = ("Fast", "Mean", "Slow", "Unit")
CONDITIONS = (*SCALES, "Mixed", "Full", "ClearTrace", "ClearBoth", "NoInhibition",
              "ExcitatoryControl", "OneStep", "Open", "Shuffled")
DENOMINATORS = {"correct": 960, "query_correct": 992, "write_correct": 128}


def read(paths):
    rows = {}
    for path in paths:
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                arm = row["condition"]
                key = (int(row["seed"]), int(row["delay"]), arm)
                if key in rows:
                    raise ValueError(f"{path}: duplicate {key}")
                removed = 496 if arm in ("NoInhibition", "ExcitatoryControl") else 0
                expected = dict(targets=960, query_pairs=992, write_pairs=128, removed_edges=removed)
                if any(int(row[name]) != count for name, count in expected.items()):
                    raise ValueError(f"{key}: wrong trial counts or lesion size")
                if any(not 0 <= int(row[m]) <= n for m, n in DENOMINATORS.items()):
                    raise ValueError(f"{key}: invalid count")
                if arm in ("OneStep", "ClearBoth") and int(row["write_correct"]):
                    raise ValueError(f"{key}: positive write pairs despite clearing")
                rows[key] = row
    expected = set(product(SEEDS, DELAYS, CONDITIONS))
    if set(rows) != expected:
        raise ValueError(f"unmatched design cells: {len(expected ^ rows.keys())}")
    for seed in SEEDS:
        for metric in DENOMINATORS:
            if rows[seed, 0, "Slow"][metric] != rows[seed, 0, "Open"][metric]:
                raise ValueError("opening writes on an empty interval must be inert")
            for arm in ("OneStep", "ClearBoth"):
                if len({rows[seed, delay, arm][metric] for delay in DELAYS}) != 1:
                    raise ValueError(f"{arm} depends on delay")
    return rows


def decisions(rows, seed):
    def ratio(arm, measure, delay=1024):
        return int(rows[seed, delay, arm][measure]) / DENOMINATORS[measure]

    def across_delays(arm, measure):
        return mean(ratio(arm, measure, delay) for delay in DELAYS)

    metrics = ("query_correct", "write_correct")
    available = all(ratio("Slow", m) - ratio("ClearBoth", m) >= 0.20 for m in metrics)
    robust = available and all(ratio("Full", m) - ratio("Slow", m) <= 0.05 for m in metrics)
    specific = all(ratio(control, "query_correct") - ratio("NoInhibition", "query_correct") >= 0.05
                   for control in ("Slow", "ExcitatoryControl"))
    mixed = all(across_delays("Mixed", m) - max(across_delays(arm, m) for arm in SCALES) >= 0.05
                for m in metrics)
    return dict(available=available, robust=robust, specific_inhibition=specific, mixed=mixed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--combine", action="store_true")
    args = parser.parse_args()
    rows = read(args.paths)
    if args.combine:
        writer = csv.DictWriter(sys.stdout, fieldnames=next(iter(rows.values())).keys(),
                                delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows[key] for key in sorted(rows))
        return
    print("delay", "condition", *DENOMINATORS, sep="\t")
    for delay, arm in product(DELAYS, CONDITIONS):
        totals = [sum(int(rows[s, delay, arm][metric]) for s in SEEDS) for metric in DENOMINATORS]
        print(delay, arm, *totals, sep="\t")
    for seed in SEEDS:
        print(seed, decisions(rows, seed), file=sys.stderr)


if __name__ == "__main__":
    main()
