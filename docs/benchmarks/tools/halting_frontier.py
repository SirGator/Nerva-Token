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
            loss = float(row["loss"])
            if key in rows or not math.isfinite(loss) or loss < 0 or not math.isfinite(key[3]) or key[3] < 0:
                raise ValueError(f"{path}: invalid or duplicate policy {key}")
            targets = int(row["targets"])
            iterations = int(row["iterations"])
            packed = int(row["packed_iterations"])
            lanes = int(row["peak_lanes"])
            if not (0 < key[1] <= key[2] and 0 < targets and targets * key[1] <= iterations <= targets * key[2]
                    and 0 < lanes <= targets and 0 < packed <= iterations <= packed * lanes):
                raise ValueError(f"{path}: invalid work counts for {key}")
            rows[key] = loss, iterations, packed, targets, row["document"]
    if not rows or len({values[3:] for values in rows.values()}) != 1:
        raise ValueError(f"{path}: inconsistent document or target count")
    return rows


def frontier(sweeps):
    grid = sweeps[0].keys()
    if any(sweep.keys() != grid for sweep in sweeps):
        raise ValueError("policy grids differ")
    if len({values[3:] for sweep in sweeps for values in sweep.values()}) != 1:
        raise ValueError("documents or target counts differ across sweeps")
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
