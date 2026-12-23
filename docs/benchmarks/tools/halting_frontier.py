"""Compare loss and executed work across matched packed halting sweeps."""

import argparse
import csv
import math
from pathlib import Path


def load_sweep(path):
    rows = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            key = row["policy"], int(row["minimum"]), int(row["maximum"]), float(row["tolerance"])
            metrics = tuple(float(row[name]) for name in ("loss", "iterations", "packed_iterations"))
            if key in rows or not all(math.isfinite(value) and value >= 0 for value in metrics):
                raise ValueError(f"{path}: invalid or duplicate policy {key}")
            loss, iterations, packed = metrics
            targets = int(row["targets"])
            if not (0 < targets <= iterations <= targets * key[2] and 0 < packed <= iterations):
                raise ValueError(f"{path}: invalid work counts for {key}")
            rows[key] = loss, iterations, packed, targets
    if not rows or len({values[-1] for values in rows.values()}) != 1:
        raise ValueError(f"{path}: inconsistent target counts")
    return rows


def frontier(sweeps):
    grid = sweeps[0].keys()
    if any(sweep.keys() != grid for sweep in sweeps):
        raise ValueError("policy grids differ")
    if len({values[-1] for sweep in sweeps for values in sweep.values()}) != 1:
        raise ValueError("target counts differ across sweeps")
    vectors = {key: tuple(value for sweep in sweeps for value in sweep[key][:3]) for key in grid}
    for key, values in vectors.items():
        dominated = any(
            all(a <= b for a, b in zip(other, values)) and any(a < b for a, b in zip(other, values))
            for other in vectors.values()
        )
        yield key, not dominated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweeps", type=Path, nargs="+")
    args = parser.parse_args()
    sweeps = [load_sweep(path) for path in args.sweeps]
    print("policy\tminimum\tmaximum\ttolerance\tpareto")
    for policy, retained in frontier(sweeps):
        print(*policy, str(retained).lower(), sep="\t")


if __name__ == "__main__":
    main()
