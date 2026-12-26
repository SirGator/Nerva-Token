"""Verify the five additive terms against H70-M's passive scores."""

import argparse
import csv
from math import fsum, isclose, isfinite
from pathlib import Path
import sys

import h70_novelty_report as novelty

TERMS = ("current", "reference", "alignment", "depression", "refractory")
HEADER = ("seed", "filler_seed", "delay", "comparison", "trials", *TERMS)


def check(row, scores):
    key = tuple(row[m] for m in HEADER[:4])
    values = [float(row[m]) for m in TERMS]
    if not all(map(isfinite, values)) or abs(values[0]) > 1e-10:
        raise ValueError(f"{key}: invalid geometry or nonconstant normalized input")
    for length, metric in ((3, "Direction"), (4, "NoRefractory"), (5, "Pattern")):
        cell = scores[(*key, metric)]
        expected = float(cell["left_sum"]) - float(cell["right_sum"])
        if row["trials"] != cell["trials"] or not isclose(
                fsum(values[:length]), expected, rel_tol=1e-10, abs_tol=1e-10):
            raise ValueError(f"{key}: decomposition differs from {metric}")


def read(paths, scores):
    rows = {}
    expected = {key[:4] for key in scores if key[3] in ("Correct", "Late")}
    for path in paths:
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream, delimiter="\t")
            if tuple(reader.fieldnames or ()) != HEADER:
                raise ValueError(f"{path}: wrong header")
            for row in reader:
                if None in row or None in row.values():
                    raise ValueError(f"{path}:{reader.line_num}: wrong column count")
                for name in ("seed", "filler_seed", "delay", "trials"):
                    row[name] = int(row[name])
                key = tuple(row[m] for m in HEADER[:4])
                if key not in expected or key in rows:
                    raise ValueError(f"unknown or duplicate cell {key}")
                check(row, scores)
                rows[key] = row
    if expected != rows.keys():
        raise ValueError("incomplete decomposition")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--combine", action="store_true")
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--positions", type=Path, default=root / "h70-position.tsv")
    parser.add_argument("--original", type=Path, default=root / "h70-novelty.tsv")
    args = parser.parse_args()
    scores = novelty.read([args.positions], positions=args.original)
    rows = read(args.paths, scores)
    if args.combine:
        writer = csv.DictWriter(sys.stdout, fieldnames=HEADER, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows[key] for key in sorted(rows))
        return
    print("set", "delay", "comparison", *TERMS, "total", sep="\t")
    for group, (fillers, delays) in novelty.SETS.items():
        for delay in delays:
            for comp in novelty.POSITIONS:
                comparisons = ("Correct", "Late") if comp == "Contrast" else (comp,)
                cells = [rows[s, f, delay, c] for s in novelty.SEEDS for f in fillers for c in comparisons]
                n = sum(cell["trials"] for cell in cells)
                means = [fsum(float(cell[m]) for cell in cells) / n for m in TERMS]
                print(group, delay, comp, *means, fsum(means), sep="\t")


if __name__ == "__main__":
    main()
