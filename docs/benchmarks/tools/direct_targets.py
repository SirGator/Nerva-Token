"""Control for auxiliary training signals on the same short two-animal sequences."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import argparse
import math
import shutil
import subprocess
import tempfile

from direct_data import read
from direct_signal import measure
from direct_stories import write

GRID = tuple(product(range(14701, 14704), ("single", "verbs", "prefix", "full")))
TIMES = (0, 32, 64, 128, 256, 384, 512, 768, 1024, 1152, 1280, 1536)


def report(path):
    groups, scores, starts, targets = defaultdict(list), defaultdict(list), defaultdict(set), {}
    for r in read(path):
        groups[int(r["seed"]), r["objective"]].append(r)
    if set(groups) != set(GRID):
        raise ValueError("unmatched controls")
    for seed, objective in GRID:
        rows = groups[seed, objective]
        expected = [("short", i) for i in TIMES] + [("long", 1536), ("no-write", 1536)]
        if [(r["stage"], int(r["updates"]), int(r["code"])) for r in rows] != [
                (s, i, j) for s, i in expected for j in range(8)]:
            raise ValueError("missing or reordered trial")
        starts[seed].add(tuple((r["margin"], r["nll"]) for r in rows[:8]))
        for r in rows:
            i, j = int(r["updates"]), int(r["code"])
            phase = "Development" if i <= 768 else "Consolidation" if i <= 1152 else "FineTuning"
            if ([r[k] for k in ("arm", "ticks", "cells", "k", "memory", "phase")] !=
                    ["both", "3", "1000", "1", "shared", phase]
                    or not math.isfinite(float(r["margin"])) or not 0 <= float(r["nll"]) < math.inf
                    or targets.setdefault((j ^ (j >> 1)) & 1, r["target"]) != r["target"]):
                raise ValueError("invalid result or crossed label")
        trained = rows[-24:-16]
        counts = [sum(float(r["margin"]) > 0 for r in rows[i:i+8]) for i in range(0, len(rows), 8)]
        mean = sum(float(r["nll"]) for r in trained) / 8
        scores[objective].append((counts[-3], mean))
        print(seed, objective, counts, "%.5f" % mean)
    if any(len(s) != 1 for s in starts.values()) or len(set(targets.values())) != 2:
        raise ValueError("mismatched initial graph or labels")
    ranks = {}
    for arm, result in scores.items():
        rank = sum(n == 8 for n, _ in result), sum(n for n, _ in result), -sum(v for _, v in result)/3
        ranks[arm] = rank
        print(arm, rank[0], rank[1], -rank[2])
    print("best", max(ranks, key=ranks.get), "pass", max(ranks.values())[0] >= 2)
    print("seconds", sum(float(g[-1]["elapsed_seconds"]) for g in groups.values()),
          "peak KiB", max(int(g[-1]["peak_rss_kib"]) for g in groups.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.report:
        return report(args.report)
    subprocess.run(["cargo", "build", "--release", "--locked", "--features",
                    "checkpoint", "--example", "neural_signal"], check=True)
    directory = Path(tempfile.mkdtemp(prefix="nerva-targets-"))
    print(directory, flush=True)
    binary = shutil.copy("target/release/examples/neural_signal", directory / "run")
    def run(key):
        seed, objective = key
        path = directory / f"{seed}-{objective}.tsv"
        return measure([binary, "--binding-micro", "--targets", str(seed), "3", "both", objective], path, {})
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        write(directory / "results.tsv", [r for g in pool.map(run, GRID) for r in g])
    report(directory / "results.tsv")


if __name__ == "__main__":
    main()
