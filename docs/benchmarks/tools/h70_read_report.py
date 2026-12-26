"""Verify the H70-G read controls and evaluate each cohort independently."""

import argparse
import csv
from itertools import product
from pathlib import Path
import sys

import h70_joint_report as joint
from h70_update_report import COUNTS, DELAYS, HEADER, TRIALS, audit_cell

COHORTS = {
    **joint.COHORTS,
    "fresh": ((1103, 1109, 1117, 1123, 1129, 1151, 1153, 1163, 1171, 1181), (941, 947)),
}
ARMS = ("OpenRead", "Scalar", "TraceOnly", "Adaptive", "QueryOnly", "StaticQuery", "PrefixOnly", "Erased")
REFERENCE = joint.REFERENCE.with_name("h70-joint-controls.tsv")


def read_design(paths, cohorts, arms):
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
    expected = {key for seeds, fillers in cohorts.values()
                for key in product(seeds, fillers, DELAYS, arms)}
    if set(rows) != expected:
        raise ValueError(f"unmatched design cells: {len(expected ^ rows.keys())}")
    for seeds, fillers in cohorts.values():
        for key in product(seeds, fillers, DELAYS, arms):
            seed, _, delay, arm = key
            if arm == "Erased" or delay == 0:
                control = rows[seed, fillers[0], 0, arm]
                if any(rows[key][m] != control[m] for m in COUNTS):
                    raise ValueError(f"{key}: inconsistent erased or zero-delay control")
    return rows


def read(paths):
    rows = read_design(paths, COHORTS, ARMS)
    prior = joint.read([REFERENCE], controls=True)
    for seeds, fillers in joint.COHORTS.values():
        for seed, filler, delay in product(seeds, fillers, DELAYS):
            key = (seed, filler, delay, "OpenRead")
            control = prior[seed, filler, delay, "JointLong"]
            if any(rows[key][m] != control[m] for m in COUNTS):
                raise ValueError(f"{key}: OpenRead differs from H70-F JointLong")
    return rows


def decisions(rows, seed, fillers):
    def gain(arm, control, delay=64, min_points=5):
        delta = sum(rows[seed, f, delay, arm]["before_and_after"]
                    - rows[seed, f, delay, control]["before_and_after"] for f in fillers)
        return 100 * delta >= min_points * len(fillers) * TRIALS

    adaptive = (all(gain("Adaptive", arm) for arm in ("OpenRead", "Scalar", "TraceOnly"))
                and all(gain("Adaptive", "OpenRead", d, -5) for d in (0, 16)))
    query = all(gain("QueryOnly", arm) for arm in ("StaticQuery", "OpenRead"))
    return dict(adaptive=adaptive, query=query, prefix=gain("Adaptive", "PrefixOnly"))


def run_report(description, reader, cohorts, arms, decide):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--combine", action="store_true")
    args = parser.parse_args()
    rows = reader(args.paths)
    if args.combine:
        writer = csv.DictWriter(sys.stdout, fieldnames=HEADER, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows[key] for key in sorted(rows))
        return
    print("cohort", "delay", "arm", *COUNTS, sep="\t")
    for cohort, (seeds, fillers) in cohorts.items():
        for delay, arm in product(DELAYS, arms):
            cells = [rows[s, f, delay, arm] for s, f in product(seeds, fillers)]
            print(cohort, delay, arm, *(sum(r[m] for r in cells) for m in COUNTS), sep="\t")
        results = {s: decide(rows, s, fillers) for s in seeds}
        for name in results[seeds[0]]:
            passing = [s for s in seeds if results[s][name]]
            print(cohort, name, f"{len(passing)}/{len(seeds)}", "pass" if len(passing) >= 8 else "fail",
                  *passing, sep="\t", file=sys.stderr)


def main():
    run_report(__doc__, read, COHORTS, ARMS, decisions)


if __name__ == "__main__":
    main()
