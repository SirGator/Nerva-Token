"""Independent test of synapse formation with Oja updates enabled."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import dialog_roles as r
import dialog_word_binding as b
import dialog_word_plasticity as p
import dialog_word_steps as w

SEEDS = range(16628, 16668)
MASKS = (0, 1, 4, 5, 9, 13)


def train(root, binary, jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(p.one, root, binary, a, s) for s, a in product(SEEDS, MASKS)]
        return {
            "version": 1,
            "engine": w.engines.digest(binary),
            "runs": [f.result() for f in futures],
        }


def verify(data):
    take = {}
    for (seed, mask), run in zip(product(SEEDS, MASKS), data["runs"], strict=True):
        plan = p.check.batches(seed, "first")
        stats = b.check_run(
            data,
            run,
            p.name(mask),
            seed,
            plan,
            p.settings(seed, mask),
            b.EPOCHS,
            b.panels(seed, "bind"),
        )
        p.trajectory(run, mask)
        take.setdefault(mask, []).append(stats)
    return take


def describe(data):
    scores = {}
    print("profile known, new, complete by stage, reliable, edges")
    for col, (mask, runs) in enumerate(verify(data).items()):
        a, x = (b.aggregate(runs, part) for part in ("train", "novel"))
        scores[p.name(mask)] = [j[-1]["novel"]["complete"] for j in runs]
        reliable = sum(
            j[-1]["novel"]["complete"] >= 8 and j[-1]["train"]["complete"] >= 17 for j in runs
        )
        edges = [int(t["curve"][-1]["edges"]) for t in data["runs"][col :: len(MASKS)]]
        print(
            p.name(mask),
            a["exact"],
            a["complete"],
            x["exact"],
            *(b.aggregate(runs, "novel", i)["complete"] for i in range(4)),
            reliable,
            min(edges),
            max(edges),
        )

    def diff(left, right):
        return [a - b for a, b in zip(scores[left], scores[right], strict=True)]

    print("contrast, gain, improved, tied, declined, primary")
    for left, right in (
        ("OF", "O"),
        ("OF", "fixed"),
        ("F", "fixed"),
        ("OF", "F"),
        ("OFP", "OP"),
        ("OFP", "fixed"),
    ):
        changes = diff(left, right)
        better = sum(x > 0 for x in changes)
        print(
            left + "-" + right,
            sum(changes),
            better,
            changes.count(0),
            sum(x < 0 for x in changes),
            ("pass" if sum(changes) >= 48 and better >= 24 else "fail")
            if (left, right) == ("OF", "O")
            else "secondary",
        )
    interaction = [a - b for a, b in zip(diff("OF", "O"), diff("F", "fixed"), strict=True)]
    print(
        "OF-O-F+fixed",
        sum(interaction),
        sum(x > 0 for x in interaction),
        interaction.count(0),
        sum(x < 0 for x in interaction),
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
