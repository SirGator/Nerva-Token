"""Check the nine direct calibration runs against the prior training archive."""
import math
from itertools import product
from pathlib import Path
import statistics
import sys

from direct_data import VOLUMES, read


def report(root):
    def index(rows, columns):
        keyed = {tuple(row[k] for k in columns): row for row in rows}
        if len(keyed) != len(rows):
            raise ValueError("duplicate trial")
        return keyed
    key = ["train_rows", "seed"]
    seeds = [str(n) for n in range(13601, 13604)]
    training = read(root / "direct-calibration-training.tsv")
    prior = [r for r in read(root / "direct-data-test.tsv") if r["data"] == "books"]
    previous = index(prior, key + ["stage", "updates"])
    check = index(training, key + ["stage", "updates"])
    if check.keys() != {k for k in previous if k[2] == "validation"}:
        raise ValueError("different training runs")
    for k, row in check.items():
        ignore = {"train_seconds", "elapsed_seconds", "peak_rss_kib"}
        if any(v != previous[k][col] for col, v in row.items() if col not in ignore):
            raise ValueError(f"unmatched training at {k}")
    results = index(read(root / "direct-calibration.tsv"), key + ["split", "mode"])
    expected = set()
    for n, seed in product(VOLUMES, seeds):
        beta = results[n, seed, "validation", "calibrated"]["beta"]
        if not 0.25 <= float(beta) <= 4.0:
            raise ValueError("temperature outside bracket")
        for split, count in (("validation", 1408), ("previous", 5632), ("new", 11264)):
            modes = ("native", "calibrated") if split == "validation" else ("native", "calibrated", "no-write", "restart")
            for mode in modes:
                tag = (n, seed, split, mode)
                expected.add(tag)
                r = results[tag]
                if int(r["scored"]) != count or float(r["beta"]) != (1. if mode == "native" else float(beta)):
                    raise ValueError("inconsistent prediction count or factor")
                if not 0 <= float(r["confidence"]) <= 1 or not 0 <= float(r["ece"]) <= 1 or not math.isfinite(float(r["nll"])):
                    raise ValueError("invalid calibration metrics")
            a, b = [results[n, seed, split, mode] for mode in ("native", "calibrated")]
            if a["hits"] != b["hits"] or split == "validation" and float(a["nll"]) < float(b["nll"]):
                raise ValueError("inconsistent calibration")
            if split != "new":
                row = previous[n, seed, "test" if split == "previous" else "validation", "1024"]
                if a["hits"] != row["hits"] or abs(float(a["nll"]) - float(row["nll"])) > 1e-4:
                    raise ValueError("could not reproduce the original scores")
    if results.keys() != expected:
        raise ValueError("unexpected rows")
    for n in VOLUMES:
        native = [float(results[n, seed, "new", "native"]["nll"]) for seed in seeds]
        for mode in ("native", "calibrated", "no-write", "restart"):
            group = [results[n, seed, "new", mode] for seed in seeds]
            print(n, mode, end=" ")
            for col in ("beta", "nll", "confidence", "ece"):
                print(f"{col}={statistics.mean(float(r[col]) for r in group):.6f}", end=" ")
            print("hits", sum(int(r["hits"]) for r in group), "gains",
                  [round(a - float(b["nll"]), 5) for a, b in zip(native, group)])


if __name__ == "__main__":
    report(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1])
