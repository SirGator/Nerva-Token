"""Fit one shared H70-D or H70-F gate by direct search on the next-token loss."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from math import isfinite
from pathlib import Path
from statistics import mean
import subprocess
import sys

INITIAL = (-3, 8, 0, 0)
RECALL = (-3, 12, 0, 8)
STEPS = (4, 16, 12, 16)


def book_scores(binary, model, book, coefficients=None):
    if coefficients is None:
        command = [binary, "--intrinsic-trace-book", model, book]
        arms = ("backbone", "intrinsic", "clear_at_boundary")
    else:
        command = [binary, "--gated-trace-book", model, book, *map(str, coefficients)]
        arms = ("gated", "gated_clear")
    output = subprocess.check_output(command, text=True)
    scores = {}
    for row in csv.DictReader(output.splitlines(), delimiter="\t"):
        key = (int(row["passage"]), row["condition"])
        nll = float(row["nll"])
        if key in scores or int(row["targets"]) != 128 or not isfinite(nll) or nll < 0:
            raise ValueError(f"invalid book measurement {key}")
        scores[key] = nll
    if scores.keys() != {(p, arm) for p in range(4) for arm in arms}:
        raise ValueError("incomplete book measurements")
    return scores


def fit(loss, rounds, jobs, start=INITIAL):
    def evaluate(params):
        value = loss(params)
        if not isfinite(value) or value < 0:
            raise ValueError("invalid fitting loss")
        return value

    params = start
    print("round", "c0", "c1", "c2", "c3", "nll", sep="\t")
    best = evaluate(params)
    print(0, *params, best, sep="\t", flush=True)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for i in range(rounds):
            candidates = []
            for axis, step in enumerate(STEPS):
                for sign in (-1, 1):
                    trial = list(params)
                    trial[axis] += sign * step / 2**i
                    candidates.append(tuple(trial))
            # Ordered map makes both the log and tie-breaking deterministic.
            for trial, value in zip(candidates, pool.map(evaluate, candidates)):
                print(i + 1, *trial, value, sep="\t", flush=True)
                if value < best:
                    params, best = trial, value
    return params


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin-dir", type=Path, default=Path("target/release/examples"))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--joint", action="store_true", help="H70-F joint retention and revision")
    modes.add_argument("--book", nargs=2, metavar=("MODEL", "BOOK"))
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    if args.book:
        def loss(params):
            scores = book_scores(args.bin_dir / "train_text", *args.book, params)
            return mean(scores[p, "gated"] for p in range(4))
        rounds = 2
    else:
        def loss(params):
            mode = "--h70-fit-joint" if args.joint else "--h70-fit-local"
            command = [args.bin_dir / "key_value_recall", mode, *map(str, params)]
            return float(subprocess.check_output(command, text=True))
        rounds = 4
    params = fit(loss, rounds, args.jobs, RECALL if args.joint else INITIAL)
    print("selected", *params, file=sys.stderr)


if __name__ == "__main__":
    main()
