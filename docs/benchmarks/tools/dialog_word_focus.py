"""Control the late fraction of reversed names while keeping the sample budget fixed."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, permutations, product
from pathlib import Path

import dialog_roles as r
import dialog_word_binding as b
import dialog_word_names as n
import dialog_word_reversal as rev
import dialog_word_steps as w

# The first 2,448 steps are identical for all the standard-size arms.
# The final 2,448 are full value assignments with k/17 reversed word pairs.
ARMS = {
    "one": (1, "mixed", 32),
    "three": (3, "mixed", 32),
    "five": (5, "mixed", 32),
    "nine": (9, "mixed", 32),
    "three-grouped": (3, "grouped", 32),
    "three-front": (3, "front", 32),
    "three-tail": (3, "tail", 32),
    "wide-one": (1, "mixed", 48),
    "wide-three": (3, "mixed", 48),
}
EPOCHS = 8


def review(seed, k, mode):
    if k not in (1, 3, 5, 9):
        raise ValueError("unbalanced exposure")
    groups = n.panels(seed, "normal")["train"]
    selected, others = [], []
    for pair, g in zip(permutations(n.names(seed, r.BALANCED), 2), groups, strict=True):
        (selected if pair[0] == pair[1][::-1] else others).append(g)
    x = b.batches_for(selected, seed, "reversed", 144 * k)
    y = b.batches_for(others, seed, "others", 144 * (17 - k))
    if mode == "mixed":
        cases = w.arrange(
            [batch[i : i + 8] for batch in x + y for i in range(0, 24, 8)], seed, "mixed"
        )
        return [tuple(chain.from_iterable(cases[i : i + 3])) for i in range(0, len(cases), 3)]
    if mode == "grouped":
        return w.arrange(x + y, seed, "mixed")
    if mode == "front":
        return x + y
    if mode == "tail":
        return y + x
    raise ValueError("unexpected review plan")


def settings(seed, arm):
    core = ARMS[arm][-1]
    return w.recipe(seed, EPOCHS, core=core, degree=core * 3 // 4, ticks=2) + [
        "--response-wait",
        "1",
    ]


def batches(seed, arm):
    return n.batches(seed, "contrast") + review(seed, *ARMS[arm][:2])


def one(root, binary, arm, seed):
    return b.run_graph(
        root,
        binary,
        arm,
        seed,
        n.panels(seed, "normal"),
        batches(seed, arm),
        settings(seed, arm),
        EPOCHS,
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


def verify(data):
    take = {}
    controls = {}
    early = {}
    for (arm, seed), run in zip(product(ARMS, b.SEEDS), data["runs"], strict=True):
        training = batches(seed, arm)
        k, _, core = ARMS[arm]
        prefix = tuple(x["sha256"] for x in run["observations"][:4])
        assert early.setdefault((seed, core), prefix) == prefix
        budget = Counter(chain.from_iterable(training))
        assert controls.setdefault((seed, k), budget) == budget
        groups = n.panels(seed, "normal")
        stats = b.check_run(data, run, arm, seed, training, settings(seed, arm), EPOCHS, groups)
        rev.detail(stats, run["observations"], groups, seed)
        take.setdefault(arm, []).append(stats)
    return take


def describe(data):
    print(
        "arm epoch train exact+groups, new exact+groups, reversed conflicts, train and held reversed groups"
    )
    for mode, runs in verify(data).items():
        for i in (3, 5, 7):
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
