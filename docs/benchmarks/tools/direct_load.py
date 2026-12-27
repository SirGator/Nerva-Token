"""Measure pair coverage, sentence length and free generation in one fixed event frame."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import math
import shutil
import subprocess
import tempfile

from direct_binding import ANIMALS, check_sentences
from direct_data import read
from direct_signal import measure
from direct_stories import write

GRID = tuple(product(range(14701, 14704), (2, 4, 12), ("short", "long")))


def run(directory, jobs):
    def train(key):
        seed, size, mode = key
        path = directory / f"{seed}-{size}-{mode}.tsv"
        detail = path.with_suffix(".free")
        command = [directory / "run", "--binding-load", str(seed), str(size), mode,
                   detail, path.with_suffix(".nvt")]
        rows = measure(command, path, {})
        return rows, [dict(seed=seed, animals=size, frame=mode, **r) for r in read(detail)]
    with ThreadPoolExecutor(jobs) as pool:
        records = list(pool.map(train, GRID))
    write(directory / "results.tsv", [r for rows, _ in records for r in rows])
    write(directory / "free.tsv", [r for _, rows in records for r in rows])


def report(directory):
    groups, outputs, prompts = defaultdict(list), defaultdict(list), defaultdict(dict)
    for r in read(directory / "results.tsv"):
        groups[int(r["seed"]), int(r["animals"]), r["frame"]].append(r)
    for r in read(directory / "free.tsv"):
        outputs[int(r["seed"]), int(r["animals"]), r["frame"], r["stage"]].append(r)
    if set(groups) != set(GRID):
        raise ValueError("unmatched trials")
    prior = defaultdict(list)
    for r in read(Path(__file__).resolve().parents[1] / "direct-binding-targets.tsv"):
        if r["objective"] == "full" and r["stage"] == "short" and r["updates"] == "1536":
            prior[int(r["seed"])].append(float(r["margin"]) > 0)
    for key in GRID:
        seed, size, mode = key
        group = groups[key]
        stages = ["fit"] * 5 + ["no-write", "length", "novel"] + (["validation"] if size == 12 else [])
        if [r["stage"] for r in group] != stages:
            raise ValueError("incomplete measurements")
        for index, r in enumerate(group):
            i = min(4, index) * 384
            phase = "Development" if i <= 768 else "Consolidation" if i <= 1152 else "FineTuning"
            stage = r["stage"]
            n = 96 if stage == "validation" else {2: 8, 4: 48, 12: 336}[size]
            if ((int(r["updates"]), int(r["rows"]), int(r["train_targets"]), r["phase"], r["vocab"]) !=
                    (i, n, (100 if mode == "short" else 124) * i, phase, "109")
                    or any(not 0 <= float(r[k]) < math.inf for k in ("train_seconds", "nll", "verb_nll"))):
                raise ValueError("changed stage or budget")
            if i < 1536:
                continue
            rows = outputs.pop(key + (stage,))
            short = (mode == "short") != (stage == "length") and stage != "novel"
            check_sentences(rows, r, prompts[size, mode], query=2, length=16 if short else 22)
            pairs = set()
            for j, line in enumerate(rows):
                words = line["prompt"].split()
                pair = tuple(sorted([list(ANIMALS).index(words[k]) // 2 for k in (5, 11)]))
                valid = pair in ((0, 1), (2, 3), (4, 5))
                if (words[3] != "steht" or words[9] != "steht" or words[5] == words[11]
                        or valid != (stage == "validation") or pair in ((0, 3), (1, 5), (2, 4))
                        or (words[2] == "Bach") != bool(j & 4)
                        or (words[-2] == "Bach") != bool(j & 2)):
                    raise ValueError("unexpected roles or held-out pair")
                pairs.add(tuple(sorted((words[5], words[11]))))
            if len(pairs) != n // 8:
                raise ValueError("incomplete pair coverage")
            if (size, mode, stage) == (2, "short", "fit"):
                hits = [x["target"].split()[0] == x["continuation"].split()[0] for x in rows]
                if hits != prior[seed]:
                    raise ValueError("earlier eight-row decisions changed")
    if outputs:
        raise ValueError("extraneous output")
    for size, mode in product((2, 4, 12), ("short", "long")):
        print(size, mode, flush=True)
        for series in zip(*(groups[seed, size, mode][4:] for seed in range(14701, 14704))):
            print(series[0]["stage"], sum(int(r["free1"]) for r in series),
                  sum(int(r["exact"]) for r in series), "out of", 3*int(series[0]["rows"]),
                  "complete pairs", [int(r["both_queries"]) for r in series], "/", int(series[0]["rows"])//2)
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
    directory = Path(tempfile.mkdtemp(prefix="nerva-load-"))
    print(directory, flush=True)
    shutil.copy("target/release/examples/neural_signal", directory / "run")
    run(directory, args.jobs)
    report(directory)


if __name__ == "__main__":
    main()
