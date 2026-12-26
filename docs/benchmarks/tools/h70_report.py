"""Validate and aggregate the predeclared H70 matrix experiment (standard library)."""

import argparse
import csv
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean
import sys

REFERENCE = (11, 37, 91)
SEEDS = (101, 137, 173, 211, 251)
FILLERS = (301, 307, 313)
DELAYS = (0, 16, 64, 256, 1024)
PROJECTIONS = ("shared", "separate")
CONDITIONS = (
    "Full", "Reset", "ClearMatrix", "ClearBoth", "ResetNoInhibition",
    "ResetExcitatoryControl", "ReadOnly", "ResetReadOnly", "Hold",
    "ResetHold", "DecayOnly", "ResetDecayOnly", "UnitRetention", "ResetUnitRetention",
)
COUNTS = ("correct", "query_correct", "write_correct", "wrong_stored")


def read(paths):
    rows = {}
    for path in paths:
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                condition = row["condition"]
                key = (int(row["seed"]), row["projection"], int(row["filler_seed"]),
                       int(row["delay"]), condition)
                if key in rows:
                    raise ValueError(f"{path}: repeated condition {key}")
                removed = 28 if condition in ("ResetNoInhibition", "ResetExcitatoryControl") else 0
                expected = dict(targets=960, query_pairs=992, write_pairs=128, updates=864,
                                train_targets=20736, removed_edges=removed)
                if any(int(row[name]) != count for name, count in expected.items()):
                    raise ValueError(f"{path}: invalid resource or test counts at {key}")
                counts = tuple(int(row[name]) for name in COUNTS)
                if not all(0 <= count <= bound for count, bound in zip(counts, (960, 992, 128, 960 - counts[0]))):
                    raise ValueError(f"{path}: out-of-range count at {key}")
                nll = float(row["nll"])
                if not isfinite(nll) or nll < 0:
                    raise ValueError(f"{path}: invalid loss at {key}")
                if condition == "ClearBoth" and counts[2] != 0:
                    raise ValueError(f"{path}: positive write pair after clearing both states at {key}")
                rows[key] = row
    return rows


def validate(rows):
    expected = set(product(REFERENCE, PROJECTIONS, (0xb24e19,), DELAYS, CONDITIONS))
    expected.update(product(SEEDS, PROJECTIONS, FILLERS, DELAYS, CONDITIONS))
    if rows.keys() != expected:
        raise ValueError(f"unmatched design cells: {len(expected ^ rows.keys())}")
    for seed, projection, filler, delay, condition in rows:
        key = seed, projection, filler, delay
        def values(name):
            return tuple(rows[key + (name,)][metric] for metric in (*COUNTS, "nll"))
        if delay == 0:
            for label in ("Hold", "DecayOnly", "UnitRetention"):
                if values(label) != values("Full") or values("Reset" + label) != values("Reset"):
                    raise ValueError(f"{key}: filler intervention changed a zero-delay score")
        if condition == "ClearBoth":
            if values(condition) != tuple(rows[seed, projection, filler, 0, condition][metric]
                                          for metric in (*COUNTS, "nll")):
                raise ValueError(f"{key}: complete reset depends on prefix")

    # The legacy study counted both directions of the same write substitution.
    baseline = Path(__file__).resolve().parents[1] / "learned-address-gate-unit-retention.tsv"
    with baseline.open(newline="") as stream:
        for ref in csv.DictReader(stream, delimiter="\t"):
            if ref["arm"] not in PROJECTIONS:
                continue
            group = [rows[seed, ref["arm"], 0xb24e19, int(ref["delay"]), "Full"]
                     for seed in REFERENCE]
            for metric, legacy, factor in (("correct", "correct", 1),
                                            ("query_correct", "query_pair_correct", 1),
                                            ("write_correct", "write_pair_correct", 2)):
                if sum(int(r[metric]) for r in group) * factor != int(ref["trained_retention_" + legacy]):
                    raise ValueError(f"legacy mismatch at {ref['arm']}/{ref['delay']}/{metric}")
            if abs(mean(float(r["nll"]) for r in group) - float(ref["trained_retention_nll"])) > 1e-8:
                raise ValueError("legacy loss mismatch")


def summarize(rows, stream):
    writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
    writer.writerow(("projection", "delay", "condition", *COUNTS, "nll"))
    for projection, delay, condition in product(PROJECTIONS, DELAYS, CONDITIONS):
        group = [rows[seed, projection, filler, delay, condition]
                 for seed, filler in product(SEEDS, FILLERS)]
        writer.writerow((projection, delay, condition, *(sum(int(r[c]) for r in group) for c in COUNTS),
                         f"{mean(float(r['nll']) for r in group):.9f}"))
    for projection in PROJECTIONS:
        for seed in SEEDS:
            def score(condition, metric):
                return mean(int(rows[seed, projection, filler, 1024, condition][metric])
                            for filler in FILLERS) / {"query_correct": 992, "write_correct": 128}[metric]
            metrics = ("query_correct", "write_correct")
            available = all(score("Reset", m) - score("ClearBoth", m) >= 0.20 for m in metrics)
            preserved = all(score("Full", m) - score("Reset", m) <= 0.05 for m in metrics)
            inhibition = all(score(c, "query_correct") - score("ResetNoInhibition", "query_correct") >= 0.05
                             for c in ("Reset", "ResetExcitatoryControl"))
            print(projection, seed, f"available={available}", f"preserved={preserved}",
                  f"specific_inhibition={inhibition}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--combine", action="store_true", help="emit sorted checked rows instead of totals")
    args = parser.parse_args()
    rows = read(args.paths)
    validate(rows)
    if args.combine:
        writer = csv.DictWriter(sys.stdout, fieldnames=next(iter(rows.values())).keys(),
                                delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows[key] for key in sorted(rows))
    else:
        summarize(rows, sys.stdout)


if __name__ == "__main__":
    main()
