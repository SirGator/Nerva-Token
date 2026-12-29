"""Independent test of reversal practice, with identical batches and direct input."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import dialog_roles as r
import dialog_word_binding as b
import dialog_word_equality_lessons as v
import dialog_word_steps as w

SEEDS = range(16608, 16628)
ARMS = dict(
    zip("ABCDEF", ("near", "shuffle", "after", "after-mixed", "before", "middle"), strict=True)
)


def plan(seed, arm):
    name = ARMS[arm]
    if name == "after-mixed":
        name = "after"
        blocks = w.arrange(v.batches(seed, name), seed, "eq-mix")
    else:
        blocks = v.batches(seed, name)
    return v.panel(seed, name), blocks, v.settings(seed, name + "-1")


def one(root, binary, arm, seed):
    g, t, opts = plan(seed, arm)
    return b.run_graph(root, binary, arm, seed, g, t, opts, b.EPOCHS)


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
    for (seed, arm), run in zip(product(SEEDS, ARMS), data["runs"], strict=True):
        groups, t, opts = plan(seed, arm)
        stats = b.check_run(data, run, arm, seed, t, opts, b.EPOCHS, groups)
        plain = v.e.panel(seed)
        for t, obs in zip(stats, run["observations"], strict=True):
            y = w.decode(obs, b.questions(groups))
            z = {q.prompt.replace("|", ""): y[q.prompt] for q in b.questions(groups)}
            for part, items in plain.items():
                values = v.e.metrics(items, z)
                assert values["complete"] == t[part]["complete"]
                t[part] = values
        take.setdefault(arm, []).append(stats)
    return take


def describe(data):
    take = verify(data)
    scores = {}
    print(
        "arm known same/complete/reverse, novel same/reverse/same-first/same-last/different, complete at 612/1224/1836/2448, reliable"
    )
    for mode, runs in take.items():
        a, x = (b.aggregate(runs, part) for part in ("train", "novel"))
        scores[mode] = [j[-1]["novel"]["complete"] for j in runs]
        reliable = sum(
            j[-1]["novel"]["complete"] >= 10 and j[-1]["train"]["complete"] >= 15 for j in runs
        )
        print(
            mode,
            a["same"],
            a["complete"],
            a["reverse"],
            x["same"],
            *(x[k] for k in v.e.CATEGORIES),
            *(b.aggregate(runs, "novel", i)["complete"] for i in range(4)),
            reliable,
        )
    for left, right in ("AB", "CD", "CA", "CE", "CF"):
        changes = [a - b for a, b in zip(scores[left], scores[right], strict=True)]
        better = sum(x > 0 for x in changes)
        print(
            left + "-" + right,
            sum(changes),
            better,
            changes.count(0),
            ("pass" if sum(changes) >= 48 and better >= 12 else "fail")
            if left == "A"
            else "secondary",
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
