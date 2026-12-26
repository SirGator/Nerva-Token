"""Compare H70-L depression with its removal just before the replacement."""

import argparse
import csv
from itertools import product
from pathlib import Path
import sys

import h70_repetition_report as repetition
from h70_update_report import COUNTS, HEADER, audit_cell

REFERENCE = Path(__file__).resolve().parents[1] / "h70-repetition.tsv"
SEEDS = repetition.SEEDS
CONDITIONS = {"Immediate": (0, (6201,)), "R1": (64, repetition.SETS["R1"]),
              "R16": (64, repetition.SETS["R16"])}
ARMS = ("Release-1", "Release-2", "Release-3")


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
                key = (row["seed"], row["filler_seed"], row["delay"], row["arm"])
                if key in rows:
                    raise ValueError(f"{path}: duplicate {key}")
                audit_cell(key, row)
                rows[key] = row
    expected = {(s, f, d, arm) for d, fillers in CONDITIONS.values()
                for s, f, arm in product(SEEDS, fillers, ARMS)}
    if set(rows) != expected:
        raise ValueError(f"unmatched design cells: {len(expected ^ rows.keys())}")
    prior = repetition.read([reference])
    controls = {}
    for key, row in rows.items():
        s, f, d, arm = key
        control = prior[s, f, d, arm.replace("Release", "Depression")]
        if row["before_all"] != control["before_all"]:
            raise ValueError(f"{key}: before_all differs from Depression")
        controls[key] = control
    return rows, controls


def totals(rows, condition, seeds=SEEDS):
    delay, fillers = CONDITIONS[condition]
    cells = [rows[s, f, delay, arm] for s, f, arm in product(seeds, fillers, ARMS)]
    return {m: sum(r[m] for r in cells) for m in COUNTS}


def wins(rows, controls, condition, metric):
    # Matched arms have exactly the same number of trials in each graph.
    return sum(totals(rows, condition, [s])[metric] > totals(controls, condition, [s])[metric]
               for s in SEEDS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--combine", action="store_true")
    args = parser.parse_args()
    rows, controls = read(args.paths, args.reference)
    if args.combine:
        writer = csv.DictWriter(sys.stdout, fieldnames=HEADER, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows[key] for key in sorted(rows))
        return
    print("condition", "arm", *COUNTS, sep="\t")
    for condition in CONDITIONS:
        for arm, cells in (("Depression", controls), ("Release", rows)):
            counts = totals(cells, condition)
            print(condition, arm, *(counts[m] for m in COUNTS), sep="\t")
        for metric in ("paired_update", "before_and_after"):
            print(condition, metric, f"{wins(rows, controls, condition, metric)}/{len(SEEDS)}",
                  sep="\t", file=sys.stderr)


if __name__ == "__main__":
    main()
