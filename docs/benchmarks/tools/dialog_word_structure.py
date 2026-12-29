"""Control neuron and edge counts when comparing developmental training."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import dialog_roles as r
import dialog_word_binding as b
import dialog_word_binding_check as check
import dialog_word_steps as w

ARMS = {
    "same-degree": (64, 24),
    "same-width": (64, 23),
    "dense": (36, 32),
    "same-start-width": (32, 32),
}


def edge_count(core, k):
    return 22 * k + core * ((k + 1) // 2) + 11 * ((k + 7) // 8)


def settings(seed, arm):
    core, degree = ARMS[arm]
    return w.recipe(seed, 4, core=core, degree=degree, ticks=2) + ["--response-wait", "1"]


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


def verify(data):
    take = {}
    plans = {}
    for (seed, arm), run in zip(product(check.SEEDS, ARMS), data["runs"], strict=True):
        if seed not in plans:
            plans[seed] = check.batches(seed, "first")
        stats = b.check_run(
            data, run, arm, seed, plans[seed], settings(seed, arm), b.EPOCHS, b.panels(seed, "bind")
        )
        core, k = ARMS[arm]
        for t in run["curve"]:
            assert int(t["neurons"]) == 22 + core and int(t["edges"]) == edge_count(core, k)
            assert int(t["born"]) == int(t["formed"]) == int(t["pruned"]) == 0
        take.setdefault(arm, []).append(stats)
    return take


def describe(data):
    print("arm edges epoch train exact+groups, new exact+groups, first/second, equal, reliable")
    for mode, runs in verify(data).items():
        for i in [1, 3]:
            a, x = (b.aggregate(runs, part, i) for part in ("train", "novel"))
            equal = x["exact"] - x["first_conflict"] - x["second_conflict"]
            reliable = sum(
                j[i]["novel"]["complete"] >= 8 and j[i]["train"]["complete"] >= 17 for j in runs
            )
            print(
                mode,
                edge_count(*ARMS[mode]),
                i + 1,
                a["exact"],
                a["complete"],
                x["exact"],
                x["complete"],
                x["first_conflict"],
                x["second_conflict"],
                equal,
                reliable,
            )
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
