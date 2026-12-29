"""Retrain the early-conflict curriculum with existing mechanisms disabled or enabled."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import dialog_roles as r
import dialog_word_binding as b
import dialog_word_binding_check as check
import dialog_word_steps as w

ARMS = ("without-writes", "without-gate", "without-both", "development")


def settings(seed, arm):
    if arm not in ARMS:
        raise ValueError(f"unknown condition {arm}")
    init = {}
    if arm in ("without-gate", "without-both"):
        init["gate"] = None
    if arm in ("without-writes", "without-both"):
        init["writes"] = 0
    return w.recipe(seed, 4, core=32, degree=24, ticks=2, plastic=arm == "development", **init) + [
        "--response-wait",
        "1",
    ]


def one(root, binary, arm, seed):
    return b.run_graph(
        root,
        binary,
        arm,
        seed,
        b.panels(seed, "bind"),
        check.batches(seed, "first"),
        settings(seed, arm),
        b.EPOCHS,
    )


def train(root, binary, jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(one, root, binary, a, s) for s, a in product(check.SEEDS, ARMS)]
        return {
            "version": 1,
            "engine": w.engines.digest(binary),
            "runs": [f.result() for f in futures],
        }


def verify(data, source):
    references = {v["seed"]: v for v in source["runs"] if v["arm"] == "first"}
    assert data["engine"] == source["engine"] and list(references) == list(check.SEEDS)
    take = {"first": []}
    for (seed, arm), run in zip(product(check.SEEDS, ARMS), data["runs"], strict=True):
        if arm == ARMS[0]:
            training = check.batches(seed, "first")
            groups = b.panels(seed, "bind")
            take["first"].append(
                b.check_run(
                    source,
                    references[seed],
                    "first",
                    seed,
                    training,
                    b.recipe(seed, "pause"),
                    b.EPOCHS,
                    groups,
                )
            )
        stats = b.check_run(data, run, arm, seed, training, settings(seed, arm), b.EPOCHS, groups)
        for t in run["curve"]:
            assert ("gate_input" in t) == (arm not in ("without-gate", "without-both"))
            assert int(t["neurons"]) == 54 + int(t["born"])
            assert int(t["edges"]) == 945 + int(t["relays"]) + int(t["formed"]) - int(t["pruned"])
            if arm != "development":
                assert int(t["born"]) == int(t["formed"]) == int(t["pruned"]) == 0
        take.setdefault(arm, []).append(stats)
    return take


def describe(data, source):
    take = verify(data, source)
    print(
        "arm epoch train exact+groups, new exact+groups, first/second, equal, reliable, differences vs reference"
    )
    for mode, runs in take.items():
        for i in [1, 3]:
            a, x = (b.aggregate(runs, part, i) for part in ("train", "novel"))
            equal = x["exact"] - x["first_conflict"] - x["second_conflict"]
            reliable = sum(
                j[i]["novel"]["complete"] >= 8 and j[i]["train"]["complete"] >= 17 for j in runs
            )
            gains = [
                u[i]["novel"]["complete"] - v[i]["novel"]["complete"]
                for u, v in zip(runs, take["first"], strict=True)
            ]
            print(
                mode,
                i + 1,
                a["exact"],
                a["complete"],
                x["exact"],
                x["complete"],
                x["first_conflict"],
                x["second_conflict"],
                equal,
                reliable,
                sum(k > 0 for k in gains),
                sum(k < 0 for k in gains),
            )
    w.costs(data["runs"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=5)
    args = cli.parse_args()
    ref = r.read(args.source)
    if args.train:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        d = train(args.train, args.binary, args.jobs)
        r.write(args.archive, d)
    describe(r.read(args.archive), ref)
