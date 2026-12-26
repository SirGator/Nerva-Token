"""Verify and summarize H70-D local gate experiments against H70-C."""

import argparse
import csv
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean
import sys

SEEDS = (801, 809, 811, 821, 823, 827, 829, 839, 853, 857)
FILLERS = (901, 907)
DELAYS = {"Now": 0, "Delay16": 16, "Delay64": 64, "Delay1024": 1024}
TASKS = (*DELAYS, "Late64")
ARMS = ("Fixed", "Initial", "Learned", "ActivityOnly", "Erased")
TRIALS = {"targets": 960, "query_pairs": 992, "write_pairs": 128}
COUNTS = ("correct", "targets", "query_correct", "query_pairs", "write_correct", "write_pairs")
HEADER = ("seed", "filler_seed", "task", "arm", *COUNTS, "nll")
REFERENCE = Path(__file__).resolve().parents[1] / "h70-diagnosis.tsv"


def audit_controls(rows):
    with REFERENCE.open(newline="") as stream:
        baseline = {(int(r["seed"]), int(r["filler_seed"]), int(r["delay"])): r
                    for r in csv.DictReader(stream, delimiter="\t") if r["arm"] == "Intrinsic"}

    def compare(key, other, fields, label):
        for field in fields:
            if float(rows[key][field]) != float(other[field]):
                raise ValueError(f"{key}: {field} differs from {label}")

    for seed, filler, task in product(SEEDS, FILLERS, TASKS):
        if task in DELAYS:
            compare((seed, filler, task, "Fixed"), baseline[seed, filler, DELAYS[task]], COUNTS, "H70-C")
        compare((seed, filler, task, "Erased"), rows[seed, FILLERS[0], "Now", "Erased"],
                (*COUNTS, "nll"), "erased reference")
        if task == "Now":
            for arm in ARMS:
                compare((seed, filler, task, arm), rows[seed, FILLERS[0], task, arm],
                        (*COUNTS, "nll"), "first filler")


def read(paths):
    rows = {}
    for path in paths:
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream, delimiter="\t")
            if tuple(reader.fieldnames or ()) != HEADER:
                raise ValueError(f"{path}: wrong header")
            for row in reader:
                if None in row or None in row.values():
                    raise ValueError(f"{path}:{reader.line_num}: wrong column count")
                key = (int(row["seed"]), int(row["filler_seed"]), row["task"], row["arm"])
                if key in rows:
                    raise ValueError(f"{path}: duplicate {key}")
                for hits, total in zip(COUNTS[::2], COUNTS[1::2]):
                    if int(row[total]) != TRIALS[total] or not 0 <= int(row[hits]) <= TRIALS[total]:
                        raise ValueError(f"{key}: invalid {hits}/{total}")
                if not isfinite(float(row["nll"])) or float(row["nll"]) < 0:
                    raise ValueError(f"{key}: invalid NLL")
                if row["arm"] == "Erased" and int(row["write_correct"]):
                    raise ValueError(f"{key}: correct write pairs after erasure")
                rows[key] = row
    expected = set(product(SEEDS, FILLERS, TASKS, ARMS))
    if set(rows) != expected:
        raise ValueError(f"unmatched design cells: {len(expected ^ rows.keys())}")
    audit_controls(rows)
    return rows


def decisions(rows, seed):
    def gain(task, control, min_points):
        for hits, total in (("query_correct", "query_pairs"), ("write_correct", "write_pairs")):
            delta = sum(int(rows[seed, f, task, "Learned"][hits]) - int(rows[seed, f, task, control][hits])
                        for f in FILLERS)
            if 100 * delta < min_points * len(FILLERS) * TRIALS[total]:
                return False
        return True

    return dict(long_recall=all(gain("Delay1024", arm, 20) for arm in ("Fixed", "Initial", "Erased")),
                acquisition=all(gain(t, "Fixed", -5) and gain(t, "Erased", 20) for t in ("Now", "Late64")),
                trace_features=gain("Delay1024", "ActivityOnly", 10))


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
    print("task", "arm", *COUNTS, "nll", sep="\t")
    for task, arm in product(TASKS, ARMS):
        cells = [rows[s, f, task, arm] for s, f in product(SEEDS, FILLERS)]
        counts = [sum(int(r[m]) for r in cells) for m in COUNTS]
        nll = mean(float(r["nll"]) for r in cells)
        print(task, arm, *counts, f"{nll:.9g}", sep="\t")
    results = {s: decisions(rows, s) for s in SEEDS}
    for name in results[SEEDS[0]]:
        passing = [s for s in SEEDS if results[s][name]]
        print(name, f"{len(passing)}/{len(SEEDS)}", "pass" if len(passing) >= 8 else "fail",
              *passing, sep="\t", file=sys.stderr)


if __name__ == "__main__":
    main()
