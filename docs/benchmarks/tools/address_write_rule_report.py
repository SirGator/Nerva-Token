"""Audit matched address-recall runs and summarize performance by split and delay."""

import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path
import sys


IDENTITY = ("seed", "arm", "split", "delay")
BUDGET = ("trained_address_coefficients", "address_coefficients", "state_floats",
          "updates", "train_targets", "targets", "query_pairs", "write_pairs")
COUNTS = ("correct", "query_pair_correct", "write_pair_correct")


def load(path):
    with path.open(newline="") as stream:
        rows = {}
        for row in csv.DictReader(stream):
            key = tuple(row[name] for name in IDENTITY)
            if key in rows:
                raise ValueError(f"{path}: duplicate result {key}")
            rows[key] = row
    if not rows:
        raise ValueError(f"{path}: no scored experiments")
    return rows


def compare(baseline, candidate):
    if baseline.keys() != candidate.keys():
        raise ValueError("the two write rules scored different experiment conditions")
    grouped = defaultdict(list)
    for (seed, arm, split, delay), row in baseline.items():
        other = candidate[seed, arm, split, delay]
        if any(row[name] != other[name] for name in BUDGET):
            raise ValueError(f"{seed}/{arm}/{split}/{delay}: mismatched budgets")
        grouped[arm, split, int(delay)].append((row, other))
    for (arm, split, delay), pairs in sorted(grouped.items()):
        targets = sum(int(a["targets"]) for a, _ in pairs)
        baseline_nll, candidate_nll = (
            math.fsum(float(pair[index]["nll"]) * int(pair[index]["targets"]) for pair in pairs)
            / targets for index in (0, 1)
        )
        counts = tuple(sum(int(pair[index][name]) for pair in pairs)
                       for name in COUNTS for index in (0, 1))
        yield (arm, split, delay, len(pairs), targets, *counts,
               f"{baseline_nll:.9f}", f"{candidate_nll:.9f}", f"{candidate_nll - baseline_nll:+.9f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("delta", type=Path)
    parser.add_argument("normalized_delta", type=Path)
    args = parser.parse_args()
    rows = list(compare(load(args.delta), load(args.normalized_delta)))
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(("arm", "split", "delay", "seeds", "targets", "delta_correct",
                     "normalized_correct", "delta_query_pair_correct", "normalized_query_pair_correct",
                     "delta_write_pair_correct", "normalized_write_pair_correct",
                     "delta_nll", "normalized_nll", "nll_change"))
    writer.writerows(rows)


if __name__ == "__main__":
    main()
