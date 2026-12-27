"""Balance the first and second targets within each update while retaining all rows."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import math
import shutil
import subprocess
import tempfile

from direct_binding import check_sentences
from direct_data import read
from direct_signal import measure
from direct_stories import write

ORDERS = ("grouped", "random", "paired", "balanced")
GRID = list(product((12, 4), ("short", "long"), ORDERS))


def run(directory, jobs):
    def train(key):
        size, mode, order = key
        path = directory / f"{size}-{mode}-{order}.tsv"
        detail = path.with_suffix(".free")
        command = [directory / "run", "--binding-load", "--batches", order,
                   "14701", str(size), mode, detail, path.with_suffix(".nvt")]
        rows = measure(command, path, dict(order=order))
        return rows, [dict(animals=size, frame=mode, order=order, **r) for r in read(detail)]
    with ThreadPoolExecutor(jobs) as pool:
        records = list(pool.map(train, GRID))
    write(directory / "results.tsv", [r for rows, _ in records for r in rows])
    write(directory / "free.tsv", [r for _, rows in records for r in rows])


def report(directory):
    groups, outputs, prompts = defaultdict(list), defaultdict(list), defaultdict(dict)
    for r in read(directory / "results.tsv"):
        groups[int(r["animals"]), r["frame"], r["order"]].append(r)
    for r in read(directory / "free.tsv"):
        outputs[int(r["animals"]), r["frame"], r["order"], r["stage"]].append(r)
    if set(groups) != set(GRID):
        raise ValueError("unmatched trials")
    starts, scores = {}, {}
    for key in GRID:
        size, mode, order = key
        group = groups[key]
        stages = ["fit"] * 5 + ["no-write", "length", "novel"] + (["validation"] if size == 12 else [])
        if [r["stage"] for r in group] != stages:
            raise ValueError("incomplete measurements")
        init = (group[0]["nll"], group[0]["verb_nll"])
        if starts.setdefault((size, mode), init) != init:
            raise ValueError("initial model mismatch")
        for index, r in enumerate(group):
            i = min(4, index) * 378
            phase = "Development" if i <= 756 else "Consolidation" if i <= 1134 else "FineTuning"
            stage = r["stage"]
            n = 96 if stage == "validation" else {4: 48, 12: 336}[size]
            count = i * size * (25 if mode == "short" else 31)
            if ((int(r["updates"]), int(r["rows"]), int(r["train_targets"]), r["phase"], r["vocab"],
                 r["seed"]) != (i, n, count, phase, "109", "14701")
                    or any(not 0 <= float(r[k]) < math.inf for k in ("train_seconds", "nll", "verb_nll"))):
                raise ValueError("changed stage or budget")
            if i < 1512:
                continue
            rows = outputs.pop(key + (stage,))
            short = (mode == "short") != (stage == "length") and stage != "novel"
            check_sentences(rows, r, prompts[size, mode], query=2, length=16 if short else 22)
            if stage == ("validation" if size == 12 else "fit"):
                scores[key] = int(r["both_queries"]), int(r["exact"]), -float(r["verb_nll"])
                first = [x["continuation"].split()[0] for x in rows]
                plausible = sum(v in x["target"].split()[::6] for x, v in zip(rows, first))
                changed = sum(first[j] != first[j ^ 2] for j in range(n) if j & 2 == 0)
        print(size, mode, order, "fit", group[4]["both_queries"], "primary", scores[key],
              "candidate", plausible, "change", changed)
    if outputs:
        raise ValueError("extraneous output")
    winner = max((k for k in GRID if k[0] == 12), key=scores.get)
    print("best", winner, "replicate", scores[winner][0] >= 34)
    print("seconds", sum(float(g[-1]["elapsed_seconds"]) for g in groups.values()),
          "peak KiB", max(int(g[-1]["peak_rss_kib"]) for g in groups.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--jobs", type=int, default=5)
    args = parser.parse_args()
    if args.report:
        return report(args.report)
    subprocess.run(["cargo", "build", "--release", "--locked", "--features",
                    "checkpoint", "--example", "neural_signal"], check=True)
    directory = Path(tempfile.mkdtemp(prefix="nerva-batches-"))
    print(directory, flush=True)
    shutil.copy("target/release/examples/neural_signal", directory / "run")
    run(directory, args.jobs)
    report(directory)


if __name__ == "__main__":
    main()
