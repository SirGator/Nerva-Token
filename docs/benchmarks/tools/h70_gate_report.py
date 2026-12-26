"""Audit H70-A2 and count successes per trained initialization."""

import argparse
import csv
from itertools import product
from math import isfinite
from pathlib import Path
import sys

SEEDS = (401, 409, 419, 421, 431, 433, 439, 443, 449, 457)
GATES = ("original", "role", "sharp")
TASKS = ("Immediate", "Keys", "Values", "Update")
METRICS = ("query", "write", "first", "other")


def read(paths):
    rows = {}
    for path in paths:
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                task = row["task"]
                key = (int(row["seed"]), row["gate"], task, int(row["filler_seed"]))
                if key in rows:
                    raise ValueError(f"{path}: duplicate {key}")
                expected = dict(targets=960, first_total=240, other_total=720,
                                query_pairs=992, write_pairs=80 if task == "Update" else 128)
                if any(int(row[name]) != count for name, count in expected.items()):
                    raise ValueError(f"{key}: wrong trial counts")
                if int(row["first_correct"]) + int(row["other_correct"]) != int(row["correct"]):
                    raise ValueError(f"{key}: inconsistent successes")
                if not isfinite(float(row["nll"])) or float(row["nll"]) < 0:
                    raise ValueError(f"{key}: invalid loss")
                for metric in METRICS:
                    if not 0 <= fraction(row, metric) <= 1:
                        raise ValueError(f"{key}: out-of-range {metric}")
                rows[key] = row
    expected = {(seed, gate, task, f) for seed, gate, task in product(SEEDS, GATES, TASKS)
                for f in ([0] if task == "Immediate" else [501, 503])}
    if set(rows) != expected:
        raise ValueError(f"unmatched design cells: {len(expected ^ rows.keys())}")
    return rows


def fraction(row, name):
    denominator = "_pairs" if name in ("query", "write") else "_total"
    return int(row[name + "_correct"]) / int(row[name + denominator])


def report(rows):
    for gate, task in product(GATES, TASKS):
        group = [r for (s, g, t, f), r in rows.items() if (g, t) == (gate, task)]
        columns = ["correct", "targets", "query_correct", "query_pairs", "write_correct",
                   "write_pairs", "first_correct", "first_total", "other_correct", "other_total"]
        print(gate, task, *(sum(int(r[col]) for r in group) for col in columns))
    for seed in SEEDS:
        def score(gate, task, name):
            return sum(fraction(rows[seed, gate, task, f], name) for f in (501, 503)) / 2
        gain = all(score("sharp", "Keys", m) - score("original", "Keys", m) >= 0.20
                   for m in ("query", "write"))
        good = all(score("sharp", "Keys", m) >= 0.90 for m in ("query", "write"))
        update = all(score("sharp", "Update", m) >= 0.90 for m in ("first", "other"))
        print(seed, f"gain={gain}", f"both_90={good}", f"update_90={update}")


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
    else:
        report(rows)


if __name__ == "__main__":
    main()
