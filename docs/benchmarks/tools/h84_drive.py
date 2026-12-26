"""Audit exploratory H84 drive conditions and cue contrasts at tick 68."""

import argparse
import csv
from itertools import product
from math import fsum, sqrt
from pathlib import Path

import h84_report
from h84_report import KINDS, RATES, SEEDS, audit, tab

ARMS = ("Rest", "Tonic", "Late")
SUFFIXES = ("", "Off", "Reset", "ResetOff")
REFERENCE = {"Start": ("Start", 0), "Quiet16": ("Hold", 16), "Quiet64": ("Hold", 64),
             "Off16": ("Off", 16), "Off64": ("Off", 64)}
STAGES = (*REFERENCE, *(cue + suffix for suffix in SUFFIXES for cue in ("Wait", "Key", "Other", "Marker")))
HEADER = ["seed", "kind", "arm", "stage", *h84_report.HEADER[4:]]
FIT_STATE = ("fit_old", "fit_new", "fit_both", "rms", "spread")


def check_controls(rows, prior):
    for seed, kind in product(SEEDS, KINDS):
        start = rows[seed, kind, "Rest", "Start"]
        late = rows[seed, kind, "Late", "Start"]
        if any(start[m] != late[m] for m in FIT_STATE):
            raise ValueError(f"{seed} {kind}: Rest and Late differ at Start")
        if prior is not None:
            for stage, point in REFERENCE.items():
                rest = rows[seed, kind, "Rest", stage]
                ref = prior[(seed, kind, *point)]
                # Both runs train the same heads on Start and Hold, even
                # when the test branch subsequently disables trace reading.
                if any(rest[m] != ref[m] for m in HEADER[4:]):
                    raise ValueError(f"{seed} {kind}: Rest {stage} differs from H84")


def read(path, main=None):
    rows = {}
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames != HEADER:
            raise ValueError(f"{path}: wrong header")
        for row in reader:
            try:
                if None in row or None in row.values():
                    raise ValueError("wrong column count")
                for field in ("seed", "trials", *RATES):
                    row[field] = int(row[field])
                for field in ("rms", "spread"):
                    row[field] = float(row[field])
                key = tuple(row[m] for m in HEADER[:4])
                if key in rows:
                    raise ValueError(f"duplicate {key}")
                audit(row)
                if row["stage"].endswith("ResetOff") or key[2:] == ("Rest", "WaitReset"):
                    if tuple(row[m] for m in RATES) != (324, 324, 108) * 2:
                        raise ValueError(f"{key}: invalid no-signal counts")
                    if row["spread"] != 0:
                        raise ValueError(f"{key}: old-value dependence without history")
                if key[2:] == ("Rest", "WaitReset") and row["rms"] != 0:
                    raise ValueError(f"{key}: nonzero activity from rest without input")
                rows[key] = row
            except ValueError as exc:
                raise ValueError(f"{path}:{reader.line_num}: {exc}") from exc
    expected = set(product(SEEDS, KINDS, ARMS, STAGES))
    if rows.keys() != expected:
        raise ValueError(f"unmatched design cells: {len(expected ^ rows.keys())}")
    check_controls(rows, h84_report.read(main) if main is not None else None)
    return rows


def report(rows):
    tab("kind", "arm", "stage", "n", *(m + "_pct" for m in RATES), "rms", "spread")
    totals = {}
    for case in product(KINDS, ARMS, STAGES):
        cells = [rows[(s, *case)] for s in SEEDS]
        hits = {m: sum(r[m] for r in cells) for m in ("trials", *RATES)}
        totals[case] = hits
        n = hits["trials"]
        scales = (sqrt(fsum(r[m] ** 2 for r in cells) / len(cells)) for m in ("rms", "spread"))
        tab(*case, n, *(f"{100*hits[m]/n:.3f}" for m in RATES), *(f"{x:.9g}" for x in scales))
    tab("kind", "arm", "suffix", "old_key_other_pp", "old_key_wait_pp",
        "fit_old_key_other_pp", "fit_old_key_wait_pp")
    for kind, arm, suffix in product(KINDS, ARMS, SUFFIXES):
        key, other, wait = (totals[kind, arm, cue + suffix] for cue in ("Key", "Other", "Wait"))
        diffs = (key[m] - ref[m] for m in ("old", "fit_old") for ref in (other, wait))
        tab(kind, arm, suffix or "On", *(f"{100*x/key['trials']:.3f}" for x in diffs))
    tab("kind", "metric", "rest_key_reset_wins", "min_advantage_pp", "max_advantage_pp")
    for kind, metric in product(KINDS, ("old", "both")):
        advantages = []
        for seed in SEEDS:
            key, other, marker = (rows[seed, kind, "Rest", cue + "Reset"]
                                  for cue in ("Key", "Other", "Marker"))
            best_control = max(other[metric], marker[metric])
            advantages.append(100 * (key[metric] - best_control) / key["trials"])
        wins = sum(d > 0 for d in advantages)
        tab(kind, metric, f"{wins}/{len(SEEDS)}", f"{min(advantages):.3f}", f"{max(advantages):.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--main", type=Path, help="check the Rest controls against h84.tsv")
    args = parser.parse_args()
    report(read(args.data, args.main))


if __name__ == "__main__":
    main()
