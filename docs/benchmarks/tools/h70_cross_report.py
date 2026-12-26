"""Audit the exploratory H70-J reader transfer across filler sequences."""

import argparse
import csv
from itertools import product
from pathlib import Path
import sys

from h70_continuous_report import COHORTS

SEEDS, FILLERS = COHORTS["test"]
PREFIXES = ("Open", "Prefix")
GROUPS = ("Short", "Matched", "Cross")
COUNTS = ("trials", "all_correct", "correct")
HEADER = ("seed", "prefix", "train_filler", "filler_seed", *COUNTS)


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
                for field in ("seed", "train_filler", "filler_seed", *COUNTS):
                    row[field] = int(row[field])
                key = (row["seed"], row["prefix"], row["train_filler"], row["filler_seed"])
                if key in rows:
                    raise ValueError(f"{path}: duplicate {key}")
                n, hits, correct = (row[m] for m in COUNTS)
                if n != 240 or not 0 <= hits <= n or not 4 * hits <= correct <= 3 * n + hits:
                    raise ValueError(f"{key}: inconsistent trial counts")
                rows[key] = row
    expected = set(product(SEEDS, PREFIXES, (0, *FILLERS), FILLERS))
    if set(rows) != expected:
        raise ValueError(f"unmatched design cells: {len(expected ^ rows.keys())}")
    return rows


def totals(rows, prefix, seeds):
    groups = {name: [0, 0, 0] for name in GROUPS}
    for seed, train, test in product(seeds, (0, *FILLERS), FILLERS):
        group = "Short" if train == 0 else "Matched" if train == test else "Cross"
        row = rows[seed, prefix, train, test]
        for i, field in enumerate(COUNTS):
            groups[group][i] += row[field]
    return groups


def wins(rows, prefix):
    count = 0
    for seed in SEEDS:
        groups = totals(rows, prefix, [seed])
        n, matched, _ = groups["Matched"]
        m, cross, _ = groups["Cross"]
        count += matched * m > cross * n
    return count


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
    print("prefix", "group", *COUNTS, sep="\t")
    for prefix in PREFIXES:
        for name, counts in totals(rows, prefix, SEEDS).items():
            print(prefix, name, *counts, sep="\t")
        print(prefix, "Matched > Cross", f"{wins(rows, prefix)}/{len(SEEDS)}", sep="\t", file=sys.stderr)


if __name__ == "__main__":
    main()
