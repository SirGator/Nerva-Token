"""Paired pilot transitions, specific recovery and sustained goals on validation only."""
import argparse
from pathlib import Path
from recovery.metrics import recovery, time_to_goal, transitions
from recovery.records import read, series
from recovery.schedule import BATCH
from recovery_pilot_report import TESTS


def duration(track, size, test):
    points = [(i * size, values[test].mean(individual=True)) for i, values in track.items()]
    t, reached = time_to_goal(points, 0.9)
    return str(t) if reached else ">" + str(t)


def compare(plan, row):
    t = plan.epochs
    increment = BATCH * int(row["A"]["12"]["curve"][-1]["update"]) // t
    acquisition, interference, relearning = [series(row[name], "A/valid")
                                              for name in ("A", "AB", "AB-A")]
    if acquisition[t] != interference[0] or interference[t] != relearning[0]:
        raise ValueError("unmatched acquisition or interference state")
    for test in TESTS:
        for unit in ("groups", "items"):
            a, b, c = [getattr(curve[t][test], unit) for curve in
                       (acquisition, interference, relearning)]
            status = transitions(a, b)
            back = recovery(a, b, c)
            print(test, unit, status, "after relearning", back)
        print("  sustained 90% (first, again)",
              duration(acquisition, increment, test), duration(relearning, increment, test))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    plan, table = read([args.archive])
    for seed, row in table.items():
        print("seed", seed)
        compare(plan, row)


if __name__ == "__main__":
    main()
