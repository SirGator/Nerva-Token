"""Audit H70-M selective corrections under continuous coupling."""

import argparse
import csv
from itertools import product
from pathlib import Path
import sys

from h70_novelty_report import SEEDS, SETS

ARMS = ("Off", "Shadow", "Pattern", "Matched")
COUNTS = ("trials", "before_all", "paired_update", "paired_preserved", "before_and_after",
          "confirmed", "ignored", "selective", "new_all")
HEADER = ("seed", "filler_seed", "delay", "arm", *COUNTS)


def audit_cell(key, row):
    n = row["trials"]
    if (n != 960 or row["before_all"] % 4 or not 0 <= row["new_all"] <= 240
            or any(not 0 <= row[m] <= n for m in COUNTS[1:-1])):
        raise ValueError(f"{key}: invalid counts")
    for metric, parts in (("before_and_after", ("before_all", "paired_update", "paired_preserved")),
                          ("selective", ("before_and_after", "confirmed", "ignored"))):
        counts = [row[m] for m in parts]
        if not sum(counts) - 2 * n <= row[metric] <= min(counts):
            raise ValueError(f"{key}: incompatible intersection {metric}")


def read(paths, seeds=SEEDS, sets=SETS, arms=ARMS):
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
                key = (row["seed"], row["filler_seed"], row["delay"], row["arm"])
                if key in rows:
                    raise ValueError(f"{path}: duplicate {key}")
                audit_cell(key, row)
                rows[key] = row
    expected = {key for fillers, delays in sets.values()
                for key in product(seeds, fillers, delays, arms)}
    if set(rows) != expected:
        raise ValueError(f"unmatched design cells: {len(expected ^ rows.keys())}")
    return rows


def totals(rows, seeds, fillers, delay, arm):
    cells = [rows[s, f, delay, arm] for s, f in product(seeds, fillers)]
    return {m: sum(r[m] for r in cells) for m in COUNTS}


def passes(rows, seed, group):
    fillers, _ = SETS[group]
    pattern, shadow, matched = (totals(rows, (seed,), fillers, 64, arm)
                                for arm in ("Pattern", "Shadow", "Matched"))
    n = pattern["trials"]
    # Equal cell sizes. New bindings use one trial per presentation, not per key.
    return (100 * (pattern["selective"] - shadow["selective"]) >= 5 * n
            and 100 * (pattern["selective"] - matched["selective"]) >= 2 * n
            and all(100 * (pattern[m] - shadow[m]) >= -3 * n
                    for m in ("paired_preserved", "confirmed", "ignored"))
            and 100 * (pattern["new_all"] - shadow["new_all"]) >= -3 * (n // 4))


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
    print("set", "delay", "arm", *COUNTS, sep="\t")
    for group, (fillers, delays) in SETS.items():
        for delay, arm in product(delays, ARMS):
            counts = totals(rows, SEEDS, fillers, delay, arm)
            print(group, delay, arm, *counts.values(), sep="\t")
        if 64 in delays:
            passing = [s for s in SEEDS if passes(rows, s, group)]
            print(group, 64, f"{len(passing)}/{len(SEEDS)}", "pass" if len(passing) >= 8 else "fail",
                  *passing, sep="\t", file=sys.stderr)


if __name__ == "__main__":
    main()
