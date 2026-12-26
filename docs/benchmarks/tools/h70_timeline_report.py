"""Audit H70-J retention timelines and compare interventions with full dynamics."""

import argparse
import csv
from itertools import product
from pathlib import Path
import sys

import h70_continuous_report as continuous

SEEDS, FILLERS = continuous.COHORTS["test"]
PREFIXES = ("Open", "Prefix")
DELAYS = (0, 1, 2, 4, 8, 16, 24, 32, 48, 64)
MODES = ("Full", "Pause", "Restore", "NoMarker", "Decay")
TRIALS = 240
COUNTS = ("trials", "all_correct", "initial_correct", "kept", "correct")
HEADER = ("seed", "filler_seed", "prefix", "delay", "mode", *COUNTS)
REFERENCE = Path(__file__).resolve().parents[1] / "h70-continuous.tsv"


def audit_cell(key, row):
    n, hits, initial, kept, correct = (row[m] for m in COUNTS)
    if n != TRIALS or not 0 <= hits <= n or not 0 <= initial <= n:
        raise ValueError(f"{key}: invalid trial counts")
    if not 4 * hits <= correct <= 4 * hits + 3 * (n - hits):
        raise ValueError(f"{key}: inconsistent individual hits")
    if not max(0, hits + initial - n) <= kept <= min(hits, initial):
        raise ValueError(f"{key}: impossible retention intersection")
    if row["delay"] == 0 and not hits == initial == kept:
        raise ValueError(f"{key}: inconsistent zero-delay retention")


def read(paths, reference=REFERENCE):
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
                key = (row["seed"], row["filler_seed"], row["prefix"], row["delay"], row["mode"])
                if key in rows:
                    raise ValueError(f"{path}: duplicate {key}")
                audit_cell(key, row)
                rows[key] = row
    expected = set(product(SEEDS, FILLERS, PREFIXES, DELAYS, MODES))
    if set(rows) != expected:
        raise ValueError(f"unmatched design cells: {len(expected ^ rows.keys())}")
    prior = continuous.read([reference])
    for key, row in rows.items():
        seed, filler, prefix, delay, mode = key
        if row["initial_correct"] != rows[seed, filler, prefix, 0, mode]["all_correct"]:
            raise ValueError(f"{key}: changed initial count")
        if delay == 0 or mode == "Decay":
            # At zero delay the only distinction is whether the marker writes.
            control = "Decay" if mode in ("NoMarker", "Decay") else "Full"
            baseline = rows[seed, FILLERS[0], prefix, delay, control]
            if any(row[m] != baseline[m] for m in COUNTS):
                raise ValueError(f"{key}: inconsistent zero-delay or decay control")
        if prefix == "Open" and mode == "Full" and delay in continuous.DELAYS:
            if 4 * row["all_correct"] != prior[seed, filler, delay, "Open"]["before_all"]:
                raise ValueError(f"{key}: differs from H70-J Open")
    return rows


def passes(rows, seed, prefix, mode):
    delta = sum(rows[seed, f, prefix, 64, mode]["all_correct"]
                - rows[seed, f, prefix, 64, "Full"]["all_correct"] for f in FILLERS)
    return 10 * delta >= len(FILLERS) * TRIALS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--combine", action="store_true")
    args = parser.parse_args()
    rows = read(args.paths, args.reference)
    if args.combine:
        writer = csv.DictWriter(sys.stdout, fieldnames=HEADER, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows[key] for key in sorted(rows))
        return
    print("prefix", "delay", "mode", *COUNTS, sep="\t")
    for prefix, delay, mode in product(PREFIXES, DELAYS, MODES):
        cells = [rows[s, f, prefix, delay, mode] for s, f in product(SEEDS, FILLERS)]
        print(prefix, delay, mode, *(sum(r[m] for r in cells) for m in COUNTS), sep="\t")
    for prefix, mode in product(PREFIXES, ("Pause", "Restore")):
        passing = [s for s in SEEDS if passes(rows, s, prefix, mode)]
        print(prefix, mode, f"{len(passing)}/{len(SEEDS)}", "pass" if len(passing) >= 8 else "fail",
              *passing, sep="\t", file=sys.stderr)


if __name__ == "__main__":
    main()
