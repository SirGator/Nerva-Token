"""Audit H70-O paired outcomes under redistribution of synaptic release."""

import argparse
import csv
from itertools import product
from pathlib import Path
import sys

from h70_correction_report import COUNTS as BASE_COUNTS, audit_cell

SEEDS = range(9101, 9111)
SETS = {"Immediate": ((0,), (0,)), "Mixed": (range(9201, 9205), (64,)),
        "Periodic": (range(9301, 9305), (64,))}
CONTEXTS = ("Live", "Restore")
ARMS = ("Predict", "Credit", "Reverse", "RandomA", "RandomB")
COUNTS = (*BASE_COUNTS, "gained", "lost")
HEADER = ("seed", "filler_seed", "delay", "context", "arm", *COUNTS)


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
                for key in product(SEEDS, fillers, delays, CONTEXTS, ARMS)}
    if set(rows) != expected:
        raise ValueError(f"unmatched design cells: {len(expected ^ rows.keys())}")
    for key, row in rows.items():
        s, f, d, context, arm = key
        reference = rows[s, f, d, context, "Predict"]
        if row["before_all"] != reference["before_all"]:
            raise ValueError(f"{key}: before_all differs from Predict")
        gained, lost = row["gained"], row["lost"]
        if arm == "Predict" and (gained or lost):
            raise ValueError(f"{key}: Predict cannot gain or lose against itself")
        # Both outcomes require a correct pre-intervention response.
        both = reference["selective"] - lost
        neither = row["before_all"] - reference["selective"] - gained
        if min(gained, lost, both, neither) < 0 or both + gained != row["selective"]:
            raise ValueError(f"{key}: incompatible paired counts")
        if d == 0 and dict(row, context="Live") != rows[s, f, d, "Live", arm]:
            raise ValueError(f"{key}: immediate controls differ")
    return rows


def totals(rows, seeds, fillers, delay, context, arm):
    cells = [rows[s, f, delay, context, arm] for s, f in product(seeds, fillers)]
    return {m: sum(r[m] for r in cells) for m in COUNTS}


def passes(rows, seed, group, context):
    fillers, _ = SETS[group]
    predict, credit, reverse, a, b = (totals(rows, (seed,), fillers, 64, context, arm)
                                      for arm in ARMS)
    n = credit["trials"]
    hits = credit["selective"]
    return (all(100 * (hits - c["selective"]) >= 2 * n for c in (predict, reverse))
            and 100 * (2 * hits - a["selective"] - b["selective"]) >= 4 * n
            and all(100 * (credit[m] - predict[m]) >= -n
                    for m in ("paired_update", "paired_preserved", "confirmed", "ignored"))
            and 100 * (credit["new_all"] - predict["new_all"]) >= -(n // 4))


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
    print("set", "context", "arm", *COUNTS, sep="\t")
    for group, (fillers, delays) in SETS.items():
        delay, = delays
        for context in CONTEXTS:
            for arm in ARMS:
                counts = totals(rows, SEEDS, fillers, delay, context, arm)
                print(group, context, arm, *counts.values(), sep="\t")
            if delay == 64:
                passing = [s for s in SEEDS if passes(rows, s, group, context)]
                print(group, context, f"{len(passing)}/{len(SEEDS)}", "pass" if len(passing) >= 8 else "fail",
                      *passing, sep="\t", file=sys.stderr)


if __name__ == "__main__":
    main()
