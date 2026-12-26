"""Audit H70-F and report update performance for each cohort separately."""

import argparse
import csv
from itertools import product
from pathlib import Path
import sys

import h70_update_report as update
from h70_update_report import COUNTS, DELAYS, HEADER, TRIALS

COHORTS = {
    "original": (update.SEEDS, update.FILLERS),
    "new": ((1009, 1013, 1019, 1021, 1031, 1033, 1039, 1049, 1051, 1061), (929, 937)),
}
ARMS = ("Baseline", "HeadOnly", "GateOnly", "Joint", "ActivityOnly", "Erased")
REFERENCE = Path(__file__).resolve().parents[1] / "h70-update.tsv"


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
                key = (row["seed"], row["filler_seed"], row["delay"], row["arm"])
                if key in rows:
                    raise ValueError(f"{path}: duplicate {key}")
                update.audit_cell(key, row)
                rows[key] = row
    expected = {key for seeds, fillers in COHORTS.values()
                for key in product(seeds, fillers, DELAYS, ARMS)}
    if set(rows) != expected:
        raise ValueError(f"unmatched design cells: {len(expected ^ rows.keys())}")
    prior = update.read([REFERENCE])
    for cohort, (seeds, fillers) in COHORTS.items():
        for key in product(seeds, fillers, DELAYS, ARMS):
            seed, filler, delay, arm = key
            if arm == "Erased" or delay == 0:
                control = rows[seed, fillers[0], 0, arm]
                if any(rows[key][m] != control[m] for m in COUNTS):
                    raise ValueError(f"{key}: inconsistent erased or zero-delay control")
            if cohort == "original" and arm == "Baseline":
                learned = prior[seed, filler, delay, "Learned"]
                if any(rows[key][m] != learned[m] for m in COUNTS):
                    raise ValueError(f"{key}: baseline differs from H70-E")
    return rows


def decisions(rows, seed, fillers):
    def gain(arm, control, min_points, metric="before_and_after"):
        n = len(fillers) * TRIALS * (6 if metric == "unchanged_correct" else 1)
        for delay in (0, 16):
            delta = sum(rows[seed, f, delay, arm][metric] - rows[seed, f, delay, control][metric]
                        for f in fillers)
            if 100 * delta < min_points * n:
                return False
        return True

    return dict(joint=gain("Joint", "Baseline", 10)
                and gain("Joint", "Baseline", -5, "before_all")
                and gain("Joint", "Baseline", -5, "unchanged_correct"),
                gate_gain=gain("Joint", "HeadOnly", 5),
                head_gain=gain("HeadOnly", "Baseline", 10))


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
    print("cohort", "delay", "arm", *COUNTS, sep="\t")
    for cohort, (seeds, fillers) in COHORTS.items():
        for delay, arm in product(DELAYS, ARMS):
            cells = [rows[s, f, delay, arm] for s, f in product(seeds, fillers)]
            print(cohort, delay, arm, *(sum(r[m] for r in cells) for m in COUNTS), sep="\t")
        results = {s: decisions(rows, s, fillers) for s in seeds}
        for name in results[seeds[0]]:
            passing = [s for s in seeds if results[s][name]]
            print(cohort, name, f"{len(passing)}/{len(seeds)}", "pass" if len(passing) >= 8 else "fail",
                  *passing, sep="\t", file=sys.stderr)


if __name__ == "__main__":
    main()
