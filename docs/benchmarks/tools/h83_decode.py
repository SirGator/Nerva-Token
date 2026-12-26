"""Audit H83 value decoding and compare the two balanced change classifiers."""

import argparse
import csv
from itertools import product
from pathlib import Path

from h83_report import KINDS, SEEDS, tab

FEATURES = ("Before", "After", "Gains")
METHODS = ("direct", "compare")
SAME, CHANGE = 324, 648
HEADER = "seed kind feature trials old new direct_same direct_change compare_same compare_change".split()


def audit(row):
    n = row["trials"]
    if n != SAME + CHANGE or not (0 <= row["old"] <= n and 0 <= row["new"] <= n):
        raise ValueError("invalid trial or value counts")
    for method in METHODS:
        same, change = row[method + "_same"], row[method + "_change"]
        if not (0 <= same <= SAME and 0 <= change <= CHANGE):
            raise ValueError(f"invalid {method} counts")
        if row["feature"] == "Before" and (row["new"] != SAME or change != 2 * (SAME - same)):
            raise ValueError(f"inconsistent Before control for {method}")
    # Whenever both values are right, their comparison must also be right.
    if row["compare_same"] + row["compare_change"] < row["old"] + row["new"] - n:
        raise ValueError("inconsistent comparison and value counts")


def read(path):
    rows = {}
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames != HEADER:
            raise ValueError(f"{path}: wrong header")
        for row in reader:
            try:
                if None in row or None in row.values():
                    raise ValueError("wrong column count")
                for field in ("seed", *HEADER[3:]):
                    row[field] = int(row[field])
                key = (row["seed"], row["kind"], row["feature"])
                if key in rows:
                    raise ValueError(f"duplicate {key}")
                audit(row)
                rows[key] = row
            except ValueError as exc:
                raise ValueError(f"{path}:{reader.line_num}: {exc}") from exc
    expected = set(product(SEEDS, KINDS, FEATURES))
    if rows.keys() != expected:
        raise ValueError(f"unmatched design cells: {len(expected ^ rows.keys())}")
    return rows


def weighted(row, method):
    # Twice as many changes as confirmations, so each confirmation counts twice.
    return 2 * row[method + "_same"] + row[method + "_change"]


def report(rows):
    tab("kind", "feature", "n", "old_pct", "new_pct",
        *(f"{m}_{part}_pct" for m, part in product(METHODS, ("same", "change", "balanced"))),
        "compare_better_graphs")
    for kind, feature in product(KINDS, FEATURES):
        cells = [rows[s, kind, feature] for s in SEEDS]
        c = {m: sum(r[m] for r in cells) for m in HEADER[3:]}
        rates = [c[m] / c["trials"] for m in ("old", "new")]
        for method in METHODS:
            same = c[method + "_same"] / (SAME * len(cells))
            change = c[method + "_change"] / (CHANGE * len(cells))
            rates.extend((same, change, (same + change) / 2))
        wins = sum(weighted(r, "compare") > weighted(r, "direct") for r in cells)
        tab(kind, feature, c["trials"], *(f"{100*r:.3f}" for r in rates), wins)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    report(read(parser.parse_args().data))


if __name__ == "__main__":
    main()
