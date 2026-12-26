"""Verify H70-F transfer to H70-D, then summarize recall and conflicting assignments."""

import argparse
import csv
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean
import sys

from h70_local_report import COUNTS, FILLERS, SEEDS, TRIALS

TASKS = ("Delay64", "Late64")
ARMS = ("Baseline", "HeadOnly", "GateOnly", "Joint", "ActivityOnly", "Erased")
CONFLICTS = ("conflicts", "conflict_original", "conflict_latest", "conflict_other")
HEADER = ("seed", "filler_seed", "task", "arm", *COUNTS, "nll", *CONFLICTS)
REFERENCE = Path(__file__).resolve().parents[1] / "h70-local.tsv"
# Conflicts among 15 assignments x 4 queried keys, each in 16 orders.
DELAY_CONFLICTS = {901: 41 * 16, 907: 45 * 16}


def audit_controls(rows):
    with REFERENCE.open(newline="") as stream:
        baseline = {(int(r["seed"]), int(r["filler_seed"]), r["task"]): r
                    for r in csv.DictReader(stream, delimiter="\t")
                    if r["arm"] == "Learned" and r["task"] in TASKS}
    for seed, filler, task in product(SEEDS, FILLERS, TASKS):
        key = (seed, filler, task)
        if key not in baseline:
            raise ValueError(f"{key}: missing H70-D Learned reference")
        for field in (*COUNTS, "nll"):
            if rows[(*key, "Baseline")][field] != baseline[key][field]:
                raise ValueError(f"{key}: {field} differs from H70-D Learned")
            if rows[(*key, "Erased")][field] != rows[seed, FILLERS[0], TASKS[0], "Erased"][field]:
                raise ValueError(f"{key}: erased {field} depends on the prefix")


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
                filler, task = int(row["filler_seed"]), row["task"]
                key = (int(row["seed"]), filler, task, row["arm"])
                if key in rows:
                    raise ValueError(f"{path}: duplicate {key}")
                for hits, total in zip(COUNTS[::2], COUNTS[1::2]):
                    if int(row[total]) != TRIALS[total] or not 0 <= int(row[hits]) <= TRIALS[total]:
                        raise ValueError(f"{key}: invalid {hits}/{total}")
                if not isfinite(float(row["nll"])) or float(row["nll"]) < 0:
                    raise ValueError(f"{key}: invalid NLL")
                if row["arm"] == "Erased" and int(row["write_correct"]):
                    raise ValueError(f"{key}: correct write pairs after erasure")
                total, original, latest, other = (int(row[field]) for field in CONFLICTS)
                expected = DELAY_CONFLICTS.get(filler) if task == "Delay64" else 0
                if total != expected or min(original, latest, other) < 0 or original + latest + other != total:
                    raise ValueError(f"{key}: invalid conflict counts")
                if not 0 <= int(row["correct"]) - original <= TRIALS["targets"] - total:
                    raise ValueError(f"{key}: original-value hits inconsistent with overall recall")
                rows[key] = row
    expected_cells = set(product(SEEDS, FILLERS, TASKS, ARMS))
    if set(rows) != expected_cells:
        raise ValueError(f"unmatched design cells: {len(expected_cells ^ rows.keys())}")
    audit_controls(rows)
    return rows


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
    print("task", "arm", *COUNTS, "nll", *CONFLICTS, sep="\t")
    for task, arm in product(TASKS, ARMS):
        cells = [rows[s, f, task, arm] for s, f in product(SEEDS, FILLERS)]
        counts = [sum(int(r[m]) for r in cells) for m in COUNTS]
        conflicts = [sum(int(r[m]) for r in cells) for m in CONFLICTS]
        nll = mean(float(r["nll"]) for r in cells)
        print(task, arm, *counts, f"{nll:.9g}", *conflicts, sep="\t")


if __name__ == "__main__":
    main()
