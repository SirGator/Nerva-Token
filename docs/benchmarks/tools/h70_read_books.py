"""Transfer frozen H70-G read coefficients to the H70-D text experiment."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from itertools import product
from pathlib import Path
from statistics import mean
import sys

from h70_fit_local import INITIAL, book_scores

WRITE = (-5, 8, -12, 0)
REFERENCE = Path(__file__).resolve().parents[1] / "h70-local-books.tsv"
BASE = ("backbone", "fixed", "initial", "learned", "learned_clear")


def reference(cells):
    rows = {}
    with REFERENCE.open(newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            key = tuple(int(row[m]) for m in ("seed", "book", "passage"))
            if key in rows or int(row["targets"]) != 128:
                raise ValueError(f"{key}: invalid H70-D reference")
            rows[key] = tuple(float(row[m]) for m in BASE)
    if set(rows) != {(s, b, p) for s, b in cells for p in range(4)}:
        raise ValueError("unmatched H70-D passages")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model37", type=Path)
    parser.add_argument("model91", type=Path)
    parser.add_argument("pg55", type=Path)
    parser.add_argument("pg16", type=Path)
    parser.add_argument("coefficients", nargs=5, type=float, metavar="C")
    parser.add_argument("--binary", type=Path, default=Path("target/release/examples/train_text"))
    args = parser.parse_args()
    models = {37: args.model37, 91: args.model91}
    books = {55: args.pg55, 16: args.pg16}
    cells = list(product(models, books))
    prior = reference(cells)
    bias, source, target, magnitude, agreement = args.coefficients
    reads = {
        "scalar": (bias, 0, 0, 0, 0),
        "trace_only": (bias, 0, 0, magnitude, 0),
        "adaptive": (bias, source, target, magnitude, agreement),
        # With bounded traces this gain rounds to one in FP32.
        "disabled": (-64, 0, 0, 0, 0),
    }

    def measure(cell):
        seed, book = cell
        paths = (args.binary, models[seed], books[book])
        fixed = book_scores(*paths)
        initial = book_scores(*paths, INITIAL)
        opened = book_scores(*paths, WRITE)
        rows = []
        for p in range(4):
            key = (seed, book, p)
            base = (fixed[p, "backbone"], fixed[p, "intrinsic"], initial[p, "gated"],
                    opened[p, "gated"], opened[p, "gated_clear"])
            if base != prior[key]:
                raise ValueError(f"{key}: NLL differs from H70-D")
            rows.append([*key, 128, *base])
        for read in reads.values():
            scores = book_scores(*paths, (*WRITE, *read))
            for p, row in enumerate(rows):
                row.extend([scores[p, "gated"], scores[p, "gated_clear"]])
                if read == reads["disabled"] and row[-2:] != [fixed[p, "backbone"]] * 2:
                    raise ValueError(f"{(seed, book, p)}: disabled read differs from backbone")
        return rows

    with ThreadPoolExecutor(max_workers=4) as pool:
        groups = list(pool.map(measure, cells))
    fields = (*BASE[:3], "open_read", "open_read_clear",
              *(arm + suffix for arm in reads for suffix in ("", "_clear")))
    print("seed", "book", "passage", "targets", *fields, sep="\t")
    print("seed", "book", *fields, sep="\t", file=sys.stderr)
    for group in groups:
        for row in group:
            print(*row, sep="\t")
        print(*group[0][:2], *map(mean, list(zip(*group))[4:]), sep="\t", file=sys.stderr)
    all_rows = [row for group in groups for row in group]
    print("all", "all", *map(mean, list(zip(*all_rows))[4:]), sep="\t", file=sys.stderr)


if __name__ == "__main__":
    main()
