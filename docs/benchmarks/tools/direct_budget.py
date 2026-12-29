"""Reproduce the paired direct-bias budget experiment from the repository root."""
import argparse
import csv
import hashlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean
import subprocess
from tempfile import TemporaryDirectory

from direct_data import read
from direct_signal import BOOKS, measure

SEEDS = range(16701, 16706)
DATA = ("stories", "books")
# Arm, neuron ceiling, bias type, expected fitted neurons.
ARMS = {"shared": (1000, "shared", 1000), "cell": (1000, "cell", 941),
        "narrow": (941, "shared", 941)}
STAGES = [("validation", 0, "Development"), ("validation", 256, "Development"),
          ("validation", 512, "Consolidation"), ("validation", 1024, "FineTuning"),
          ("test", 1024, "FineTuning"), ("no-write", 1024, "FineTuning")]


def audit(rows):
    runs = defaultdict(list)
    for row in rows:
        key = (int(row["seed"]), row["data"], row["arm"])
        runs[key].append(row)
    if set(runs) != set(product(SEEDS, DATA, ARMS)):
        raise ValueError("incomplete or unexpected trial grid")
    for (_, data, arm), records in runs.items():
        if [(r["stage"], int(r["updates"]), r["phase"]) for r in records] != STAGES:
            raise ValueError("unexpected training or evaluation schedule")
        ceiling, bias, n = ARMS[arm]
        expected = (ceiling, n, 16, n * 16 + (n + 1 if bias == "cell" else 2), n * 16, n * 64)
        for r in records:
            observed = tuple(int(r[k]) for k in ("ceiling", "neurons", "degree", "parameters",
                                                "synapses", "visits"))
            if observed != expected or (r["bias"], r["gain"], r["temperature"], r["lr"]) != (
                    bias, "1", "0.125", "0.004"):
                raise ValueError("mismatched graph or learning configuration")
            sequences = 64 if r["stage"] == "validation" else (128 if data == "stories" else 256)
            if (int(r["scored"]) != sequences * 22 or int(r["train_targets"]) != int(r["updates"]) * 88
                    or not isfinite(float(r["nll"])) or float(r["nll"]) < 0
                    or not 0 <= int(r["hits"]) <= int(r["scored"])):
                raise ValueError("invalid exposure, hit count or loss")
            if any(not isfinite(float(r[k])) or float(r[k]) < 0
                   for k in ("elapsed_seconds", "train_seconds", "peak_rss_kib")):
                raise ValueError("invalid resource measurement")
            if data == "stories":
                hits, pairs = int(r["verbs"]), int(r["pairs"])
                if not 0 <= 2 * pairs <= hits <= sequences // 2 + pairs:
                    raise ValueError("inconsistent paired hits")
                if not 0 <= int(r["positive"]) <= sequences // 2 or not all(
                        isfinite(float(r[k])) for k in ("margin", "rms")):
                    raise ValueError("invalid counterfactual measurement")
                if r["stage"] == "test":
                    if not 0 <= int(r["free_pairs"]) <= sequences // 2:
                        raise ValueError("invalid free pair count")
                elif r["free_pairs"] != "NA":
                    raise ValueError("unexpected generation outside the test stage")
            elif any(r[k] != "NA" for k in ("verbs", "pairs", "free_pairs")):
                raise ValueError("unexpected story scores on prose")
    for seed, data in product(SEEDS, DATA):
        a, b = [runs[seed, data, arm][0] for arm in ("narrow", "cell")]
        if any(a[k] != b[k] for k in ("nll", "hits", "verbs", "pairs", "margin", "rms")):
            raise ValueError("same-width models disagree at initialization")
    return {key: run[4] for key, run in runs.items()}


def decision(test, data):
    """Count starts meeting the symmetric, predeclared primary threshold."""
    field, direction, threshold = (("pairs", 1, Decimal(8)) if data == "stories"
                                   else ("nll", -1, Decimal("0.02")))
    differences = [
        direction * (Decimal(test[seed, data, "cell"][field])
                     - Decimal(test[seed, data, "shared"][field]))
        for seed in SEEDS
    ]
    cell = sum(d >= threshold for d in differences)
    shared = sum(d <= -threshold for d in differences)
    return cell, shared, "cell" if cell >= 4 else "shared" if shared >= 4 else "inconclusive"


def report(rows):
    test = audit(rows)
    for data in DATA:
        cell, shared, outcome = decision(test, data)
        print(data, "primary criterion", outcome, "cell", cell, "shared", shared)
        for arm in ARMS:
            records = [test[seed, data, arm] for seed in SEEDS]
            print(arm, "nll", f'{mean(float(r["nll"]) for r in records):.6f}',
                  "hits", sum(int(r["hits"]) for r in records), end="")
            if data == "stories":
                print(" pairs", sum(int(r["pairs"]) for r in records),
                      "free", sum(int(r["free_pairs"]) for r in records), end="")
            print()
        for other in ("shared", "narrow"):
            for field in (("pairs", "free_pairs", "nll") if data == "stories" else ("nll",)):
                delta = [float(test[seed, data, "cell"][field]) - float(test[seed, data, other][field])
                         for seed in SEEDS]
                print("cell minus", other, field, [round(d, 6) for d in delta],
                      "mean", round(mean(delta), 6))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--report", type=Path)
    mode.add_argument("--output", type=Path)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--books", type=Path, default=Path("../../Messungen/token-text/gutenberg-prose"))
    args = parser.parse_args()
    if args.report:
        report(read(args.report))
        return
    if args.output.exists() or args.jobs < 1:
        parser.error("use a new output file and a positive worker count")
    for number, digest in BOOKS.items():
        if hashlib.sha256((args.books / f"pg{number}.raw").read_bytes()).hexdigest() != digest:
            raise ValueError(f"unmatched source pg{number}")
    subprocess.run(["cargo", "build", "--release", "--locked", "--offline",
                    "--example", "neural_signal"], check=True)
    with TemporaryDirectory(prefix="nerva-seed-budget-") as folder:
        def run(job):
            seed, data, arm = job
            ceiling, bias, _ = ARMS[arm]
            cmd = ["target/release/examples/neural_signal", data, str(seed), "1", "0.125", "0.004",
                   bias, "fresh", "--seed-budget", str(ceiling), "16", "16002", "64000"]
            if data == "books":
                cmd.append(args.books)
            path = Path(folder) / f"{seed}-{data}-{arm}.tsv"
            return measure(cmd, path, {"arm": arm, "ceiling": str(ceiling)})

        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            rows = [r for group in pool.map(run, product(SEEDS, DATA, ARMS)) for r in group]
    report(rows)
    with args.output.open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
