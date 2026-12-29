"""Independent graphs with identical batches and counterbalanced name pairs."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, product
from pathlib import Path

import dialog_roles as r
import dialog_word_binding as b
import dialog_word_curriculum as c
import dialog_word_steps as w

SEEDS = range(16568, 16588)
ARMS = ("first", "shuffle", "last", "uniform")


def batches(seed, arm):
    if arm not in ARMS:
        raise ValueError(f"unknown condition {arm}")
    if arm == "uniform":
        return c.batches(seed, "uniform")
    seq = c.batches(seed, "strong")
    if arm == "shuffle":
        return w.arrange(seq, seed, "paired-order")
    if arm == "last":
        return seq[1080:] + seq[:1080]
    return seq


def one(root, binary, arm, seed):
    return b.run_graph(
        root,
        binary,
        arm,
        seed,
        b.panels(seed, "bind"),
        batches(seed, arm),
        b.recipe(seed, "pause"),
        b.EPOCHS,
    )


def train(root, binary, jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(one, root, binary, a, s) for s, a in product(SEEDS, ARMS)]
        return {
            "version": 1,
            "engine": w.engines.digest(binary),
            "runs": [f.result() for f in futures],
        }


def both(groups, y):
    return sum(
        all(y[q.prompt] == q.answer for q in chain(u, v))
        for u, v in zip(groups[::2], groups[1::2], strict=True)
    )


def verify(data):
    take = {}
    controls = {}
    for (seed, arm), run in zip(product(SEEDS, ARMS), data["runs"], strict=True):
        training = batches(seed, arm)
        if arm != "uniform":
            count = Counter(training)
            assert controls.setdefault(seed, count) == count
        groups = b.panels(seed, "bind")
        stats = b.check_run(
            data, run, arm, seed, training, b.recipe(seed, "pause"), b.EPOCHS, groups
        )
        for t in run["curve"]:
            assert (int(t["neurons"]), int(t["edges"])) == (54, 945)
        for row, d in zip(stats, run["observations"], strict=True):
            y = w.decode(d, b.questions(groups))
            assert all(
                row[k]["n"] == n * 8 and row[k]["groups"] == n
                for k, n in (("train", 18), ("novel", 12))
            )
            row["novel"]["both"] = both(groups["novel"], y)
        take.setdefault(arm, []).append(stats)
    return take


def outcomes(take):
    gains = [
        x[-1]["novel"]["complete"] - y[-1]["novel"]["complete"]
        for x, y in zip(take["first"], take["shuffle"], strict=True)
    ]
    reliable = sum(
        x[-1]["novel"]["complete"] >= 8 and x[-1]["train"]["complete"] >= 17 for x in take["first"]
    )
    n = sum(v > 0 for v in gains)
    return {
        "gain": sum(gains),
        "improved": n,
        "unchanged": gains.count(0),
        "reliable": reliable,
        "order": sum(gains) >= 48 and n >= 15,
        "threshold": reliable >= 16,
    }


def describe(data):
    take = verify(data)
    print("arm epoch train exact+groups, new exact+groups+pairs, first/second, equal, reliable")
    for mode, runs in take.items():
        for i in range(b.EPOCHS):
            a, x = (b.aggregate(runs, part, i) for part in ("train", "novel"))
            equal = x["exact"] - x["first_conflict"] - x["second_conflict"]
            reliable = sum(
                r[i]["novel"]["complete"] >= 8 and r[i]["train"]["complete"] >= 17 for r in runs
            )
            print(
                mode,
                i + 1,
                a["exact"],
                a["complete"],
                x["exact"],
                x["complete"],
                x["both"],
                x["first_conflict"],
                x["second_conflict"],
                equal,
                reliable,
            )
    print(outcomes(take))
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
