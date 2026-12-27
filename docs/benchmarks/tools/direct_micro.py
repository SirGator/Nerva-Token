"""Audit eight two-animal prompts in the training partition only."""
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

ARMS = {"cue": (0, 2), "memory": (0, 1), "select": (0, 1, 2, 3),
        "cross": (0, 2, 5, 7), "both": tuple(range(8))}
TIMES = (0, 32, 64, 128, 256, 384, 512)


def report(path):
    grid = list(product(("first", "full"), ARMS))
    groups = defaultdict(list)
    for r in read(path):
        groups[r["objective"], r["arm"]].append(r)
    if set(groups) != set(grid):
        raise ValueError("unmatched controls")
    starts, targets = set(), {}
    for key in grid:
        rows, ids = groups[key], ARMS[key[1]]
        schedule = [("short", i) for i in TIMES] + [("long", 512), ("no-write", 512)]
        expected = [(s, i, j) for s, i in schedule for j in range(8)]
        if [(r["stage"], int(r["updates"]), int(r["code"])) for r in rows] != expected:
            raise ValueError("missing or reordered trial")
        starts.add(tuple((r["margin"], r["nll"]) for r in rows[:8]))
        for r in rows:
            i, j = int(r["updates"]), int(r["code"])
            phase = "Development" if i <= 256 else "Consolidation" if i <= 384 else "FineTuning"
            if ([r[k] for k in ("seed", "ticks", "cells", "k", "memory", "phase")] !=
                    ["14701", "3", "1000", "1", "shared", phase]
                    or not math.isfinite(float(r["margin"])) or not 0 <= float(r["nll"]) < math.inf
                    or targets.setdefault((j ^ (j >> 1)) & 1, r["target"]) != r["target"]):
                raise ValueError("invalid result or crossed label")
        def accuracy(items, indices):
            return sum(float(items[i]["margin"]) > 0 for i in indices)
        trained = rows[-24:-16]
        print(*key, "training", [accuracy(rows[i:i+8], ids) for i in range(0, 56, 8)],
              "min", "%.4f" % min(float(trained[i]["margin"]) for i in ids),
              "nll", "%.4f" % (sum(float(trained[i]["nll"]) for i in ids)/len(ids)),
              "all, gap, no-write", accuracy(trained, range(8)), accuracy(rows[-16:-8], ids),
              accuracy(rows[-8:], ids))
    if len(starts) != 1 or len(set(targets.values())) != 2:
        raise ValueError("mismatched initial graph or labels")
    print("seconds", sum(float(g[-1]["elapsed_seconds"]) for g in groups.values()),
          "peak KiB", max(int(g[-1]["peak_rss_kib"]) for g in groups.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    if args.report:
        return report(args.report)
    subprocess.run(["cargo", "build", "--release", "--locked", "--features",
                    "checkpoint", "--example", "neural_signal"], check=True)
    directory = Path(tempfile.mkdtemp(prefix="nerva-micro-"))
    print(directory, flush=True)
    binary = shutil.copy("target/release/examples/neural_signal", directory / "run")
    def run(key):
        objective, arm = key
        path = directory / f"{objective}-{arm}.tsv"
        return measure([binary, "--binding-micro", "14701", "3", arm, objective], path, {})
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        groups = pool.map(run, product(("first", "full"), ARMS))
        write(directory / "results.tsv", [r for g in groups for r in g])
    report(directory / "results.tsv")


if __name__ == "__main__":
    main()
