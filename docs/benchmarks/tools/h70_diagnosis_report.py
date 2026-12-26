"""Audit and summarize the H70-C delay sweep and its matched controls."""

import argparse
import csv
from itertools import product
from math import isfinite, sqrt
from pathlib import Path
from statistics import mean
import sys

SEEDS = (801, 809, 811, 821, 823, 827, 829, 839, 853, 857)
FILLERS = (901, 907)
DELAYS = (0, 1, 4, 16, 64, 256, 1024)
ARMS = ("Intrinsic", "Erased", "DecayOnly", "BeforeMarker", "Matched", "MatchedErased")
TRIALS = {"targets": 960, "query_pairs": 992, "write_pairs": 128}
COUNTS = ("correct", "targets", "query_correct", "query_pairs", "write_correct", "write_pairs")
RMS = ("trace_rms", "drift_rms", "pair_trace_rms", "pair_response_rms")
STATE = (*RMS, "saturated_fraction")
HEADER = ("seed", "filler_seed", "delay", "arm", *COUNTS, *STATE)
REFERENCE = Path(__file__).resolve().parents[1] / "h70-intrinsic-stream.tsv"


def audit_controls(rows):
    with REFERENCE.open(newline="") as stream:
        baseline = {(int(r["seed"]), int(r["filler_seed"]), r["arm"]): r
                    for r in csv.DictReader(stream, delimiter="\t") if r["task"] == "Ambiguous"}
    for seed, filler, delay in product(SEEDS, FILLERS, DELAYS):
        def compare(arm, other, fields, label):
            row = rows[seed, filler, delay, arm]
            for name in fields:
                if float(row[name]) != float(other[name]):
                    raise ValueError(f"{seed} {filler} {delay} {arm}: {name} differs from {label}")

        for arm, original in (("Matched", "Intrinsic"), ("MatchedErased", "Erased")):
            compare(arm, rows[seed, filler, delay, original], STATE, original)
        if delay == 0:
            compare("BeforeMarker", rows[seed, filler, 0, "DecayOnly"],
                    (*COUNTS, *STATE), "DecayOnly")
        for arm in ARMS if delay == 0 else ("DecayOnly", "Erased", "MatchedErased"):
            compare(arm, rows[seed, FILLERS[0], delay, arm], (*COUNTS, *STATE), "first filler")
        if delay == 1024:
            for arm, old in (("Intrinsic", "Intrinsic"), ("Erased", "IntrinsicErased")):
                compare(arm, baseline[seed, filler, old], COUNTS, "archived ambiguous stream")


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
                arm = row["arm"]
                key = (int(row["seed"]), int(row["filler_seed"]), int(row["delay"]), arm)
                if key in rows:
                    raise ValueError(f"{path}: duplicate {key}")
                for hits, total in zip(COUNTS[::2], COUNTS[1::2]):
                    if int(row[total]) != TRIALS[total] or not 0 <= int(row[hits]) <= TRIALS[total]:
                        raise ValueError(f"{key}: invalid {hits}/{total}")
                if any(not isfinite(float(row[m])) or float(row[m]) < 0 for m in STATE):
                    raise ValueError(f"{key}: invalid state measurement")
                if float(row["saturated_fraction"]) > 1 or float(row["trace_rms"]) > 0.9:
                    raise ValueError(f"{key}: trace outside bounds")
                if arm in ("Erased", "MatchedErased"):
                    if int(row["write_correct"]) or any(float(row[m]) for m in STATE if m != "drift_rms"):
                        raise ValueError(f"{key}: residual information after erasure")
                if arm == "DecayOnly" and float(row["drift_rms"]):
                    raise ValueError(f"{key}: nonzero drift of reference")
                rows[key] = row
    expected = set(product(SEEDS, FILLERS, DELAYS, ARMS))
    if set(rows) != expected:
        raise ValueError(f"unmatched design cells: {len(expected ^ rows.keys())}")
    audit_controls(rows)
    return rows


def decisions(rows, seed):
    def gain(delay, arm, control):
        for hits, total in (("query_correct", "query_pairs"), ("write_correct", "write_pairs")):
            delta = sum(int(rows[seed, f, delay, arm][hits]) - int(rows[seed, f, delay, control][hits])
                        for f in FILLERS)
            if 5 * delta < len(FILLERS) * TRIALS[total]:  # At least 20 percentage points.
                return False
        return True

    return dict(immediate=gain(0, "Intrinsic", "Erased"),
                interference=gain(1024, "DecayOnly", "Intrinsic"),
                readout=gain(1024, "Matched", "Intrinsic") and gain(1024, "Matched", "MatchedErased"))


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
    print("delay", "arm", *COUNTS, *STATE, sep="\t")
    for delay, arm in product(DELAYS, ARMS):
        cells = [rows[s, f, delay, arm] for s, f in product(SEEDS, FILLERS)]
        counts = [sum(int(r[m]) for r in cells) for m in COUNTS]
        # All cells have equal sample counts for each respective measurement.
        pooled = [sqrt(mean(float(r[m]) ** 2 for r in cells)) for m in RMS]
        pooled.append(mean(float(r["saturated_fraction"]) for r in cells))
        print(delay, arm, *counts, *(f"{x:.9g}" for x in pooled), sep="\t")
    results = {s: decisions(rows, s) for s in SEEDS}
    for name in results[SEEDS[0]]:
        passing = [s for s in SEEDS if results[s][name]]
        print(name, f"{len(passing)}/{len(SEEDS)}", "pass" if len(passing) >= 8 else "fail",
              *passing, sep="\t", file=sys.stderr)


if __name__ == "__main__":
    main()
