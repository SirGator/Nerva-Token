"""Evaluate the frozen H70-D text gate on the two transfer books."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean
import sys

from h70_fit_local import INITIAL, book_scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model37", type=Path)
    parser.add_argument("model91", type=Path)
    parser.add_argument("pg55", type=Path)
    parser.add_argument("pg16", type=Path)
    parser.add_argument("coefficients", nargs=4, type=float)
    parser.add_argument("--binary", type=Path, default=Path("target/release/examples/train_text"))
    args = parser.parse_args()
    models = {37: args.model37, 91: args.model91}
    books = {55: args.pg55, 16: args.pg16}
    cells = list(product(models, books))

    def measure(cell):
        seed, book = cell
        paths = (args.binary, models[seed], books[book])
        fixed = book_scores(*paths)
        initial = book_scores(*paths, INITIAL)
        fitted = book_scores(*paths, args.coefficients)
        rows = []
        for p in range(4):
            rows.append((seed, book, p, 128, fixed[p, "backbone"], fixed[p, "intrinsic"],
                         initial[p, "gated"], fitted[p, "gated"], fitted[p, "gated_clear"]))
        return rows

    print("seed", "book", "passage", "targets", "backbone", "fixed", "initial",
          "learned", "learned_clear", sep="\t")
    deltas = []
    wins = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for rows in pool.map(measure, cells):
            for row in rows:
                print(*row, sep="\t")
            baseline, fixed, initial, fitted, cleared = (mean(col) for col in list(zip(*rows))[4:])
            print(*rows[0][:2], baseline, fixed, initial, fitted, cleared, file=sys.stderr)
            deltas.append(fitted - baseline)
            wins += fitted < min(baseline, initial)
    print("delta", mean(deltas), "wins", wins, "pass" if mean(deltas) <= -0.001 and wins >= 3
          else "fail", file=sys.stderr)


if __name__ == "__main__":
    main()
