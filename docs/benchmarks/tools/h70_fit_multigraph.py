"""H70-H. Fit the H70-G read rule on ten graphs, then validate without retuning."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from functools import cache
from math import isfinite
from pathlib import Path
import subprocess
import sys

from h70_fit_read import fit

SEARCH = (881, 883, *range(1201, 1209))
VALIDATION = tuple(range(1301, 1311))
PAIR = (6, -12, 16, 0, 0)
HEADER = ("stage", "c0", "c1", "c2", "c3", "c4", "nll", *(f"seed_{s}" for s in SEARCH))


def search(score, jobs):
    # All candidate evaluations use a single pool of Rust processes. The
    # outer pool only schedules independent candidates within the same stage.
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        @cache
        def losses(params):
            values = tuple(pool.map(lambda seed: score(seed, params), SEARCH))
            if any(not isfinite(x) or x < 0 for x in values):
                raise ValueError(f"invalid H70-H loss for {params}")
            return values

        def report(stage, params, value):
            print(stage, *params, value, *losses(params), sep="\t", flush=True)

        print(*HEADER, sep="\t", flush=True)
        return fit(lambda p: sum(losses(p)) / len(SEARCH), 7, report=report)


def validation_passes(open_read, pair, multi):
    # Apply inclusive margins to the archived decimal values.
    baseline, prior, current = (Decimal(str(x)) for x in (open_read, pair, multi))
    margin = Decimal("0.01")
    return prior - current >= margin and current - baseline <= margin


def validate(score, params, jobs):
    bias, _, _, magnitude, _ = params
    rules = ((), PAIR, (bias, 0, 0, magnitude, 0), params)
    print("seed", "open_read", "pair", "static", "multi", sep="\t")
    passing = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        tasks = [(seed, rule) for seed in VALIDATION for rule in rules]
        results = pool.map(lambda task: score(*task), tasks)
        for seed in VALIDATION:
            row = [next(results) for _ in rules]
            if any(not isfinite(x) or x < 0 for x in row):
                raise ValueError(f"invalid validation NLL on {seed}")
            print(seed, *row, sep="\t", flush=True)
            if validation_passes(row[0], row[1], row[3]):
                passing.append(seed)
    print("validation", f"{len(passing)}/{len(VALIDATION)}",
          "pass" if len(passing) >= 8 else "fail", *passing, file=sys.stderr)
    return passing


def graph_loss(binary, seed, params):
    command = [binary, "--h70-graph-loss", str(seed), *map(str, params)]
    return float(subprocess.check_output(command, text=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("target/release/examples/key_value_recall"))
    parser.add_argument("--jobs", type=int, default=16)
    parser.add_argument("--validate", nargs=5, type=int, metavar="C")
    args = parser.parse_args()

    def score(seed, params):
        return graph_loss(args.binary, seed, params)

    if args.validate:
        validate(score, tuple(args.validate), args.jobs)
    else:
        print("selected", *search(score, args.jobs), file=sys.stderr)


if __name__ == "__main__":
    main()
