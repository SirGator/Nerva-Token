"""H70-I. Search local retrieval dynamics and validate frozen coefficients."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations, product
from math import isfinite
from pathlib import Path
from statistics import mean
import subprocess
import sys

SEARCH = tuple(range(1701, 1707))
VALIDATION = tuple(range(1751, 1757))
AXES = "CDEF"


def subsets():
    yield "A", ()
    yield "B", ()
    for size in range(1, len(AXES) + 1):
        for selected in combinations(AXES, size):
            yield "".join(selected), tuple(0.5 if k in selected else 0 for k in AXES)


def evaluate(pool, score, tasks):
    def run(task):
        seed, (name, params) = task
        arm = name if name in ("A", "B", "Instant") else "H"
        nll = score(seed, arm, params)
        if not isfinite(nll) or nll < 0:
            raise ValueError(f"invalid H70-I loss for {seed} {name} {params}")
        return nll

    # Schedule the full Cartesian product before collecting results in order.
    return pool.map(run, tasks)


def search(score, jobs):
    print("stage", "name", *AXES, "nll", *(f"seed_{s}" for s in SEARCH), sep="\t", flush=True)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        def stage(index, candidates):
            tasks = ((seed, candidate) for candidate in candidates for seed in SEARCH)
            results = evaluate(pool, score, tasks)
            for name, params in candidates:
                values = tuple(next(results) for _ in SEARCH)
                loss = mean(values)
                print(index, name, *(params or (0, 0, 0, 0)), loss, *values, sep="\t", flush=True)
                if sum(x > 0 for x in params) >= 2:
                    yield loss, params

        # min keeps the first tie. Later rounds keep the incumbent on ties.
        best = min(stage(0, list(subsets())), key=lambda item: item[0])
        selected = best[1]
        for index, step in enumerate((0.25, 0.125), start=1):
            options = [(x - step, x + step) if x else (0,) for x in best[1]]
            candidates = [("H", params) for params in product(*options)]
            for trial in stage(index, candidates):
                if trial[0] < best[0]:
                    best = trial
    return selected, best[1]


def validate(score, params, jobs):
    if not all(0 <= x <= 1 for x in params) or sum(x > 0 for x in params) < 2:
        raise ValueError("expected at least two active strengths in [0, 1]")
    selected = tuple(0.5 if x > 0 else 0 for x in params)
    rules = [(name, p) for name, p in subsets() if len(name) == 1]
    rules.extend([("G", selected), ("H", params), ("Instant", params)])
    print("seed", *(name for name, _ in rules), sep="\t", flush=True)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        results = evaluate(pool, score, product(VALIDATION, rules))
        for seed in VALIDATION:
            row = tuple(next(results) for _ in rules)
            print(seed, *row, sep="\t", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("target/release/examples/key_value_recall"))
    parser.add_argument("--jobs", type=int, default=18)
    parser.add_argument("--validate", nargs=4, type=float, metavar=tuple(AXES))
    args = parser.parse_args()

    def score(seed, arm, params):
        command = [args.binary, "--h70-dynamics-loss", str(seed), arm, *map(str, params)]
        return float(subprocess.check_output(command, text=True))

    if args.validate:
        validate(score, tuple(args.validate), args.jobs)
    else:
        selected, tuned = search(score, args.jobs)
        print("G", *selected, file=sys.stderr, flush=True)
        print("H", *tuned, file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
