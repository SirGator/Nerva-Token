"""Do existing time scales or updates change sensitivity to letter order?"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import dialog_roles as r
import dialog_word_binding as b
import dialog_word_names as n
import dialog_word_reversal as rev
import dialog_word_steps as w

ARMS = {
    "base": (2, 1, {}),
    "one": (1, 2, {}),
    "later": (2, 2, {}),
    "late": (2, 4, {}),
    "three": (3, 0, {}),
    "three-plus": (3, 1, {}),
    "four": (4, 0, {}),
    "open": (2, 1, {"gate": None}),
    "silent": (2, 1, {"writes": 0}),
    "slow": (2, 1, {"memory": 0.65}),
    "gentle": (2, 1, {"gate": (-1, 4, -0.5)}),
    "plastic": (2, 1, {"plastic": True}),
}


def settings(seed, arm):
    ticks, wait, init = ARMS[arm]
    args = w.recipe(seed, 4, core=32, degree=24, ticks=ticks, **init)
    return args + (["--response-wait", str(wait)] if wait else [])


def one(root, binary, arm, seed):
    return b.run_graph(
        root,
        binary,
        arm,
        seed,
        n.panels(seed, "contrast"),
        n.batches(seed, "contrast"),
        settings(seed, arm),
        b.EPOCHS,
    )


def train(root, binary, jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(one, root, binary, a, s) for a, s in product(ARMS, b.SEEDS)]
        return {
            "version": 1,
            "engine": w.engines.digest(binary),
            "runs": [f.result() for f in futures],
        }


def verify(data, source):
    take = {}
    plans = {}
    reference = {x["seed"]: x for x in source["runs"] if x["arm"] == "contrast"}
    for (arm, seed), run in zip(product(ARMS, b.SEEDS), data["runs"], strict=True):
        if seed not in plans:
            plans[seed] = n.batches(seed, "contrast")
        if arm == "base":
            assert run["final"] == reference[seed]["final"]
            for x, y in zip(run["observations"], reference[seed]["observations"], strict=True):
                assert x["sha256"] == y["sha256"] and x["outputs"] == y["outputs"]
        groups = n.panels(seed, "contrast")
        stats = b.check_run(
            data, run, arm, seed, plans[seed], settings(seed, arm), b.EPOCHS, groups
        )
        rev.detail(stats, run["observations"], groups, seed)
        take.setdefault(arm, []).append(stats)
    return take


def describe(data, source):
    print(
        "arm epoch train exact+groups, new exact+groups, reversed conflicts, train and held reversed groups"
    )
    for mode, runs in verify(data, source).items():
        for i in (1, 3):
            a, x, s, t = (
                b.aggregate(runs, part, i)
                for part in ("train", "novel", "train-reverse", "novel-reverse")
            )
            print(
                mode,
                i + 1,
                a["exact"],
                a["complete"],
                x["exact"],
                x["complete"],
                s["first_conflict"] + s["second_conflict"],
                t["first_conflict"] + t["second_conflict"],
                s["complete"],
                t["complete"],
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
