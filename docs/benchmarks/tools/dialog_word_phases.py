"""Fixed-batch phase timing and independent replication of the longer trace comparison."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import dialog_roles as r
import dialog_word_binding as b
import dialog_word_extended as x
import dialog_word_names as n
import dialog_word_reversal as rev
import dialog_word_steps as w

SEEDS = range(16688, 16708)
SHORT = ((612, 1224), (1224, 1836), (612, 1836), (612, 2142), (1224, 2142), (1224, 2447))
LONG = (1224, 2448)
ARMS = {f"{a}-{z}-{s}": (a, z, s) for (a, z), s in product((*SHORT, LONG), (0.65, 0))}


def settings(seed, arm):
    a, z, s = ARMS[arm]
    epochs = 8 if (a, z) == LONG else 4
    return w.recipe(seed, epochs, core=32, degree=24, ticks=1, writes=s) + [
        "--response-wait",
        "2",
        "--phase-ends",
        str(a),
        str(z),
    ]


def one(root, binary, arm, seed):
    opts = settings(seed, arm)
    seq = x.batches(seed, "A" if opts[0] == "8" else "B")
    return b.run_graph(root, binary, arm, seed, n.panels(seed, "normal"), seq, opts, int(opts[0]))


def train(root, binary, jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(one, root, binary, a, s) for s, a in product(SEEDS, ARMS)]
        return {
            "version": 1,
            "engine": w.engines.digest(binary),
            "runs": [f.result() for f in futures],
        }


def verify(data):
    take = {}
    plans = {}
    for (seed, arm), run in zip(product(SEEDS, ARMS), data["runs"], strict=True):
        opts = settings(seed, arm)
        a, z, _s = ARMS[arm]
        if (seed, opts[0]) not in plans:
            plans[seed, opts[0]] = x.batches(seed, "A" if opts[0] == "8" else "B")
        seq = plans[seed, opts[0]]
        g = n.panels(seed, "normal")
        rows = b.check_run(data, run, arm, seed, seq, opts, int(opts[0]), g)
        rev.detail(rows, run["observations"], g, seed)
        steps = []
        for t in run["curve"]:
            j = int(t["update"])
            assert t["phase"] == (
                "Development" if j <= a else "Consolidation" if j <= z else "FineTuning"
            )
            assert int(t["neurons"]) == 54 and int(t["edges"]) == 945
            steps.append(j)
        assert steps == sorted(set(steps)) and {a, z, len(seq)}.issubset(steps)
        take.setdefault(arm, []).append(rows)
    return take


def describe(data):
    scores = {}
    print(
        "phase ends and writing, known, new hits, complete, reverse, remaining, reliable, reverse stages"
    )
    for mode, runs in verify(data).items():
        a, x, z = (b.aggregate(runs, part) for part in ("train", "novel", "novel-reverse"))
        scores[mode] = [j[-1]["novel-reverse"]["complete"] for j in runs]
        reliable = sum(
            r >= 10 and j[-1]["novel"]["complete"] - r >= 114
            for r, j in zip(scores[mode], runs, strict=True)
        )
        print(
            mode,
            a["complete"],
            x["exact"],
            x["complete"],
            z["complete"],
            x["complete"] - z["complete"],
            reliable,
            *(b.aggregate(runs, "novel-reverse", i)["complete"] for i in range(len(runs[0]))),
        )
        if mode == "1224-1836-0.65":
            remain = x["complete"] - z["complete"]
    for left, right in (("1224-1836-0.65", "612-1224-0.65"), ("1224-2448-0", "1224-2448-0.65")):
        changes = [a - b for a, b in zip(scores[left], scores[right], strict=True)]
        better = sum(x > 0 for x in changes)
        worse = sum(x < 0 for x in changes)
        passed = (
            (sum(changes) >= 96 and better >= 12 and remain >= 2280)
            if left.endswith("0.65")
            else (sum(changes) >= 24 and better > worse)
        )
        print(left, right, sum(changes), better, changes.count(0), worse, passed)
    w.costs(data["runs"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=4)
    args = cli.parse_args()
    if args.train:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        d = train(args.train, args.binary, args.jobs)
        r.write(args.archive, d)
    describe(r.read(args.archive))
