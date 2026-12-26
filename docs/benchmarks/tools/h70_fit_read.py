"""Fit nested H70-G read rules using only H70-F training and validation splits."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from math import isfinite
from pathlib import Path
import subprocess
import sys


def fit(loss, jobs, *, report=None):
    params = (0, 0, 0, 0, 0)
    best = float("inf")
    if report is None:
        print("stage", "c0", "c1", "c2", "c3", "c4", "nll", sep="\t")
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for stage in range(5):
            if stage == 0:
                moves = [(0, x) for x in (0, -1, 1, -3, 3, -6, 6)]
            elif stage == 1:
                moves = [(3, x) for x in (-6, 6, -12, 12, -24, 24)]
            else:
                moves = [(axis, sign * (step >> (stage - 2)))
                         for axis, step in ((1, 16), (2, 16), (4, 32))
                         for sign in (-1, 1)]
            candidates = []
            for axis, delta in moves:
                trial = list(params)
                trial[axis] += delta
                candidates.append(tuple(trial))
            # The previous winner is the zero-change candidate in every later stage.
            for trial, value in zip(candidates, pool.map(loss, candidates)):
                if not isfinite(value) or value < 0:
                    raise ValueError(f"invalid H70-G loss for {trial}")
                if report is None:
                    print(stage, *trial, value, sep="\t", flush=True)
                else:
                    report(stage, trial, value)
                if value < best:
                    params, best = trial, value
    return params


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("target/release/examples/key_value_recall"))
    parser.add_argument("--jobs", type=int, default=7)
    args = parser.parse_args()

    def loss(params):
        command = [args.binary, "--h70-fit-read", *map(str, params)]
        return float(subprocess.check_output(command, text=True))

    print("selected", *fit(loss, args.jobs), file=sys.stderr)


if __name__ == "__main__":
    main()
