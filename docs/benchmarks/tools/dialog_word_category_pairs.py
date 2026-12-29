"""Vary category co-occurrences while keeping literal names, prompts and evidence paired."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, permutations, product
from pathlib import Path

import dialog_roles as r
import dialog_word_binding as b
import dialog_word_names as n
import dialog_word_steps as w
import dialog_word_worlds as u

# K=only X,Y. T=only M,N. L and R use M,N on just the first or second side.
ROLES = {"K": ("XY", "XY"), "T": ("MN", "MN"), "L": ("MN", "XY"), "R": ("XY", "MN")}
ARMS = {
    "known": "KK",
    "left": "LL",
    "right": "RR",
    "cross": "LR",
    "together": "KT",
    "first": "LR",
    "last": "RL",
    "only": "TT",
}


def group(a, z, which, world):
    return [
        w.Case(a + i + "|" + z + j + "?" + q, u.answer(c, world))
        for i, j in product(*ROLES[which])
        for q, c in ((a, i), (z, j))
    ]


def blocks(seed, which, world, pairs):
    return [group(a, z, which, world) for a, z in permutations(n.names(seed, pairs), 2)]


def content(seed, world):
    return {
        f"{which}-{part}": blocks(seed, which, world, pairs)
        for part, pairs in (("train", r.BALANCED), ("new", r.HELD))
        for which in ROLES
    }


def panel(groups):
    return {
        "train": list(chain.from_iterable(groups[q + "-train"] for q in ROLES)),
        **{k: g for k, g in groups.items() if k.endswith("-new")},
    }


def batches(seed, arm, items):
    sequence = ARMS[arm]
    pre = [g[2:6] for g in items["K-train"]]
    result = b.batches_for(pre, seed, "world/V/0", 2448)
    a, z = [b.batches_for(items[k + "-train"], seed, "class/late", 1224) for k in sequence]
    if arm in ("first", "last"):
        return result + a + z
    return result + [x for pair in zip(a, z, strict=True) for x in pair]


def one(root, binary, arm, seed, world):
    items = content(seed, world)
    return b.run_graph(
        root,
        binary,
        arm + "-" + world,
        seed,
        panel(items),
        batches(seed, arm, items),
        u.settings(seed),
        u.EPOCHS,
        u.ALPHABET,
    )


def train(root, binary, jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        futures = [
            pool.submit(one, root, binary, a, s, d) for a, s, d in product(ARMS, b.SEEDS, u.WORLDS)
        ]
        return {
            "version": 1,
            "engine": w.engines.digest(binary),
            "runs": [f.result() for f in futures],
        }


def verify(data):
    return verify_plan(data, ARMS, batches, lambda seed, arm: u.settings(seed))


def verify_plan(data, arms, schedule, settings, seeds=b.SEEDS):
    take = {}
    early = {}
    examples = {}
    for (arm, seed, world), run in zip(product(arms, seeds, u.WORLDS), data["runs"], strict=True):
        groups = content(seed, world)
        tasks = panel(groups)
        seq = schedule(seed, arm, groups)
        opts = settings(seed, arm)
        b.check_run(data, run, arm + "-" + world, seed, seq, opts, u.EPOCHS, tasks, u.ALPHABET)
        hashes = tuple(obs["sha256"] for obs in run["observations"][:4])
        assert early.setdefault((seed, tuple(opts)), hashes) == hashes
        if arm in ("cross", "together"):
            counts = Counter(
                (q.prompt[:2], q.prompt[4:6], q.prompt[-2:], i, q.prompt[i])
                for q in chain.from_iterable(seq[2448:])
                for i in (2, 6)
            )
            assert examples.setdefault(seed, counts) == counts
        inputs = w.sha("".join(q.prompt + "\n" for q in chain.from_iterable(seq)))
        predictions = [w.decode(obs, b.questions(tasks), u.ALPHABET) for obs in run["observations"]]
        if world == "12":
            first = inputs, groups, predictions, run["final"]
        else:
            events, g0, left, reference = first
            assert inputs == events
            if arm == "known":
                assert run["final"] == reference and left == predictions
            take.setdefault(arm, []).append(
                [
                    {k: u.outcomes(g0[k], groups[k], x, z) for k in groups}
                    for x, z in zip(left, predictions, strict=True)
                ]
            )
    return take


def describe(data):
    print_metrics(verify(data), data)


def print_metrics(verified, data):
    print(
        "arm epoch known T groups, new K/T/L/R groups, new T hits/both/invariant/equal/first/second"
    )
    for mode, runs in verified.items():
        for i in (3, 5, 7):
            a, x = (b.aggregate(runs, k, i) for k in ("T-train", "T-new"))
            print(
                mode,
                i + 1,
                a["complete"],
                *(b.aggregate(runs, k + "-new", i)["complete"] for k in "KTLR"),
                x["correct"],
                x["exact_both"],
                x["same"],
                x["equal_hits"],
                x["conflict_left"],
                x["conflict_right"],
            )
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
