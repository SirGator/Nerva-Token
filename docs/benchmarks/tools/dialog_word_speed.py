"""Preregistered replication of two versus four ticks and three versus nine neighbours."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import dialog_roles as r
import dialog_word_diversity as base
import dialog_word_steps as w

SEEDS = range(16548, 16568)
ARMS = {
    "nine-2": ("nine", 2),
    "nine-4": ("nine", 4),
    "three-2": ("local", 2),
    "three-4": ("local", 4),
}


def panel(seed, arm):
    tasks = base.panel(seed, arm)
    tasks["double"] = [[w.Case(c + c + "?", c + c + ".")] for c in base.ALPHABET]
    return tasks


def one(root, binary, name, seed):
    arm, ticks = ARMS[name]
    return base.one(
        root, binary, name, seed, base.batches(seed, arm), panel(seed, arm), {"ticks": ticks}
    )


def train(root, binary, jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(one, root, binary, a, s) for a, s in product(ARMS, SEEDS)]
        return {
            "version": 1,
            "engine": w.engines.digest(binary),
            "runs": [f.result() for f in futures],
        }


def verify(data):
    take = {}
    hashes = {}
    for (name, seed), run in zip(product(ARMS, SEEDS), data["runs"], strict=True):
        arm, ticks = ARMS[name]
        assert (name, seed) == (run["arm"], run["seed"])
        rows = base.batches(seed, arm)
        base.audit(seed, arm, rows)
        stats = base.check(data, run, rows, panel(seed, arm), {"ticks": ticks})
        assert run["train"] == hashes.setdefault((seed, arm), run["train"])
        assert all((int(c["neurons"]), int(c["edges"])) == (50, 538) for c in run["curve"])
        assert all(
            (x["novel"]["groups"], x["letters"]["groups"], x["double"]["groups"]) == (12, 12, 12)
            for x in stats
        )
        take.setdefault(name, []).append(stats)
    return take


def meets(results):
    return sum(s["novel"]["complete"] >= 10 for s in results), sum(
        s["letters"]["exact"] == 12 for s in results
    )


def describe(data):
    counts = {}
    for arm, rows in verify(data).items():
        print(arm)
        for i, col in enumerate(zip(*rows, strict=True)):
            let, seen, new, doubled = [
                sum((x[k] for x in col), Counter())
                for k in ("letters", "practice", "novel", "double")
            ]
            print(
                i + 1,
                let["exact"],
                seen["exact"],
                seen["n"],
                new["first"],
                new["word"],
                new["exact"],
                new["complete"],
                doubled["exact"],
                meets(col),
            )
        counts[arm] = [s[-1]["novel"]["complete"] for s in rows]
        print(counts[arm])
    for name in ("nine-4", "three-2"):
        delta = [a - b for a, b in zip(counts["nine-2"], counts[name], strict=True)]
        print(name, sum(delta), sum(d > 0 for d in delta), delta.count(0))
    w.costs(data["runs"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=5)
    args = cli.parse_args()
    if args.train:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        d = train(args.train, args.binary, args.jobs)
        r.write(args.archive, d)
    describe(r.read(args.archive))
