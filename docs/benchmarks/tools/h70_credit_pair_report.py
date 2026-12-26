"""Audit H70-O single-pair interventions and summarize the valid trials."""

import argparse
import csv
from itertools import product
from math import fsum, isfinite
from pathlib import Path
import sys

from h70_credit_report import CONTEXTS, SEEDS, SETS as CREDIT_SETS

SETS = {group: CREDIT_SETS[group] for group in ("Mixed", "Periodic")}
RANKS = ("top_wins", "top_ties", "other_wins", "other_ties", "top_better", "equal")
CHANGES = ("top_gained", "top_lost", "other_gained", "other_lost")
SUMS = ("delta", "top_gap", "other_gap", "top_margin", "other_margin")
SPARES = ("top_spare", "other_spare")
METRICS = ("trials", "skipped", *SUMS, *RANKS, *SPARES, *CHANGES, "max_error")
HEADER = ("seed", "filler_seed", "delay", "context", *METRICS)


def audit_cell(key, row):
    n = row["trials"]
    if not 0 < n <= 1920 or n + row["skipped"] != 1920:
        raise ValueError(f"{key}: invalid trial counts")
    for fields in (RANKS, CHANGES):
        for a, b in zip(fields[::2], fields[1::2]):
            if min(row[a], row[b]) < 0 or row[a] + row[b] > n:
                raise ValueError(f"{key}: invalid {a} and {b}")
    delta, top, other, *signed = (float(row[m]) for m in (*SUMS, *SPARES))
    if not 0 < delta <= .9 * n or not 0 < other <= top <= 4 * n:
        raise ValueError(f"{key}: delta or score gap out of bounds")
    if not all(map(isfinite, signed)) or not 0 <= float(row["max_error"]) <= 1e-5:
        raise ValueError(f"{key}: invalid margin or budget error")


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
                for field in ("seed", "filler_seed", "delay", "trials", "skipped", *RANKS, *CHANGES):
                    row[field] = int(row[field])
                key = tuple(row[m] for m in HEADER[:4])
                if key in rows:
                    raise ValueError(f"{path}: duplicate {key}")
                audit_cell(key, row)
                rows[key] = row
    expected = {key for fillers, delays in SETS.values()
                for key in product(SEEDS, fillers, delays, CONTEXTS)}
    if set(rows) != expected:
        raise ValueError(f"unmatched design cells: {len(expected ^ rows.keys())}")
    return rows


def totals(rows, seeds, fillers, delay, context):
    cells = [rows[s, f, delay, context] for s, f in product(seeds, fillers)]
    counts = {m: sum(r[m] for r in cells) for m in ("trials", "skipped", *RANKS, *CHANGES)}
    counts.update({m: fsum(float(r[m]) for r in cells) for m in (*SUMS, *SPARES)})
    counts["max_error"] = max(float(r["max_error"]) for r in cells)
    return counts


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
    print("set", "context", *METRICS, sep="\t")
    for group, (fillers, delays) in SETS.items():
        delay, = delays
        for context in CONTEXTS:
            counts = totals(rows, SEEDS, fillers, delay, context)
            print(group, context, *(counts[m] for m in METRICS), sep="\t")


if __name__ == "__main__":
    main()
