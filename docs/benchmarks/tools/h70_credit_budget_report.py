"""Audit H70-O release budgets and the largest per-group conservation error."""

import argparse
import csv
from itertools import product
from math import fsum, isclose, isfinite
from pathlib import Path
import sys

from h70_credit_report import CONTEXTS, SEEDS, SETS

EVENTS = {"Change": 1920, "Confirm": 960, "Distractor": 960, "New": 240}
COUNTS = ("steps", "pairs")
SUMS = ("budget", "moved", "advantage")
HEADER = ("seed", "filler_seed", "delay", "context", "event", *COUNTS, *SUMS, "max_error")


def audit_cell(key, row):
    steps, pairs = (row[m] for m in COUNTS)
    if steps != EVENTS.get(row["event"]) or not 0 <= pairs <= 1024 * steps:
        raise ValueError(f"{key}: invalid event counts")
    budget, moved, advantage, error = (float(row[m]) for m in (*SUMS, "max_error"))
    if not all(isfinite(x) and x >= 0 for x in (budget, moved, advantage, error)):
        raise ValueError(f"{key}: invalid measurement")
    if budget > 2048 * 1.8 * steps or error > 1e-5:
        raise ValueError(f"{key}: budget or group error out of bounds")
    if not pairs and (moved or advantage):
        raise ValueError(f"{key}: redistribution without pairs")
    for field, value, limit in (("moved", moved, budget / 2), ("advantage", advantage, 8 * moved)):
        if value > limit and not isclose(value, limit, rel_tol=1e-10, abs_tol=1e-10):
            raise ValueError(f"{key}: {field} exceeds limit")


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
                for field in ("seed", "filler_seed", "delay", *COUNTS):
                    row[field] = int(row[field])
                key = tuple(row[m] for m in HEADER[:5])
                if key in rows:
                    raise ValueError(f"{path}: duplicate {key}")
                audit_cell(key, row)
                rows[key] = row
    expected = {key for fillers, delays in SETS.values()
                for key in product(SEEDS, fillers, delays, CONTEXTS, EVENTS)}
    if set(rows) != expected:
        raise ValueError(f"unmatched design cells: {len(expected ^ rows.keys())}")
    for seed, event in product(SEEDS, EVENTS):
        live = rows[seed, 0, 0, "Live", event]
        if dict(live, context="Restore") != rows[seed, 0, 0, "Restore", event]:
            raise ValueError(f"{seed} {event}: immediate controls differ")
    return rows


def totals(rows, seeds, fillers, delay, context, event):
    cells = [rows[s, f, delay, context, event] for s, f in product(seeds, fillers)]
    return {**{m: sum(r[m] for r in cells) for m in COUNTS},
            **{m: fsum(float(r[m]) for r in cells) for m in SUMS},
            "max_error": max(float(r["max_error"]) for r in cells)}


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
    print("set", "context", "event", *COUNTS, *SUMS, "max_error", sep="\t")
    for group, (fillers, delays) in SETS.items():
        delay, = delays
        for context, event in product(CONTEXTS, EVENTS):
            counts = totals(rows, SEEDS, fillers, delay, context, event)
            print(group, context, event, *counts.values(), sep="\t")


if __name__ == "__main__":
    main()
