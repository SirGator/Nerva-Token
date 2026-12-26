"""Replay the same H70-G search for five disjoint pairs of H70-H search graphs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from math import isfinite
from pathlib import Path
from statistics import mean
import sys

from h70_fit_multigraph import PAIR, SEARCH, VALIDATION, graph_loss
from h70_fit_read import fit

ROOT = Path(__file__).resolve().parents[1]
PAIRS = tuple(zip(SEARCH[::2], SEARCH[1::2]))
FIELDS = ("stage", "c0", "c1", "c2", "c3", "c4", "nll")


def rows(name):
    with (ROOT / f"h70-{name}.tsv").open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def run(score, output, jobs):
    # Reuse only the per-seed losses, never a ten-graph mean.
    known = {}
    for row in rows("multigraph-fit"):
        params = tuple(int(row[f"c{i}"]) for i in range(5))
        for seed in SEARCH:
            known[seed, params] = float(row[f"seed_{seed}"])

    def evaluate(key):
        if key in known:
            return known[key]
        value = score(*key)
        if not isfinite(value) or value < 0:
            raise ValueError(f"invalid loss for {key}")
        return value

    def search(pair):
        trace = []
        values = {}

        def loss(params):
            a, b = [evaluate((s, params)) for s in pair]
            values[params] = (a, b)
            return (a + b) / 2

        def log(stage, params, nll):
            trace.append((stage, *params, nll, *values[params]))

        selected = fit(loss, jobs, report=log)
        if pair == PAIRS[0]:
            reference = [tuple(row[k] for k in FIELDS) for row in rows("read-fit")]
            if selected != PAIR or [tuple(map(str, r[:7])) for r in trace] != reference:
                raise ValueError("first pair does not reproduce H70-G")
        return selected, trace

    # Execute one pair at a time to cap concurrent Rust processes.
    selected = []
    with (output / "pairs-fit.tsv").open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(("first", "second", *FIELDS, "first_nll", "second_nll"))
        for pair in PAIRS:
            params, trace = search(pair)
            writer.writerows((*pair, *r) for r in trace)
            selected.append(params)
            print("pair", *pair, "selected", *params, file=sys.stderr, flush=True)

    prior = {int(r["seed"]): r for r in rows("multigraph-validation")}
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        keys = list(dict.fromkeys((s, p) for s in VALIDATION for p in selected))
        results = dict(zip(keys, pool.map(evaluate, keys)))
    with (output / "pairs-validation.tsv").open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(("seed", "open_read", "multi", *(f"pair_{a}_{b}" for a, b in PAIRS)))
        for s in VALIDATION:
            losses = [results[s, p] for p in selected]
            if losses[0] != float(prior[s]["pair"]):
                raise ValueError(f"pair differs from H70-H on {s}")
            writer.writerow((s, prior[s]["open_read"], prior[s]["multi"], *losses))
    for pair, p in zip(PAIRS, selected):
        print(*pair, mean(results[s, p] for s in VALIDATION),
              sum(results[s, p] < float(prior[s]["open_read"]) for s in VALIDATION),
              sep="\t", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--binary", type=Path, default=Path("target/release/examples/key_value_recall"))
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    run(lambda s, p: graph_loss(args.binary, s, p), args.output, args.jobs)


if __name__ == "__main__":
    main()
