"""Independent matched trial with held category pairs and new name sets."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, product
from pathlib import Path

import dialog_roles as r
import dialog_word_binding as b
import dialog_word_category_bridge as t
import dialog_word_category_pairs as p
import dialog_word_steps as w
import dialog_word_worlds as u

SEEDS = range(16728, 16748)
ARMS = ("base", "spaced", "block", "shuffle", "complete")


def is_primary(batch):
    return batch[0].prompt[2] in "XY" and batch[0].prompt[6] in "XY"


def batches(seed, arm, groups):
    if arm == "base":
        return p.batches(seed, "cross", groups)
    if arm == "complete":
        return t.batches(seed, arm, groups)
    ref = t.batches(seed, "rare", groups)
    if arm == "spaced":
        return ref
    if arm == "block":
        return ref[:2448] + sorted(ref[2448:], key=is_primary, reverse=True)
    if arm == "shuffle":
        return ref[:2448] + w.arrange(ref[2448:], seed, "check/categories/shuffle")
    raise ValueError(arm)


def one(root, binary, arm, seed, world):
    groups = p.content(seed, world)
    return b.run_graph(
        root,
        binary,
        arm + "-" + world,
        seed,
        p.panel(groups),
        batches(seed, arm, groups),
        u.settings(seed),
        u.EPOCHS,
        u.ALPHABET,
    )


def train(root, binary, jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        # Interleave arms while training, then use a stable order in the archive.
        runs = {
            (a, s, d): pool.submit(one, root, binary, a, s, d)
            for s, a, d in product(SEEDS, ARMS, u.WORLDS)
        }
        return {
            "version": 1,
            "engine": w.engines.digest(binary),
            "runs": [runs[key].result() for key in product(ARMS, SEEDS, u.WORLDS)],
        }


def inspect_schedule(seed, world):
    groups = p.content(seed, world)
    all_batches = {k: batches(seed, k, groups) for k in ARMS}
    ref = all_batches["spaced"]
    for k, seq in all_batches.items():
        assert len(seq) == 4896 and seq[:2448] == ref[:2448]
        assert sum(is_primary(v) for v in seq[2448:]) == {"base": 0, "complete": 612}.get(k, 204)
        if k in ("block", "shuffle"):
            assert Counter(ref) == Counter(seq)
        if k == "block":
            assert all(map(is_primary, seq[2448:2652]))
            for condition in (True, False):
                assert [v for v in ref[2448:] if is_primary(v) == condition] == [
                    v for v in seq[2448:] if is_primary(v) == condition
                ]
        assert sum(
            x.prompt[2] in "MN" and x.prompt[6] in "MN" for x in chain.from_iterable(seq)
        ) == (14688 if k == "complete" else 0)


def verify(data):
    for seed, world in product(SEEDS, u.WORLDS):
        inspect_schedule(seed, world)
    return p.verify_plan(data, ARMS, batches, lambda seed, arm: u.settings(seed), SEEDS)


def stats(scores):
    by_seed = {k: [a[-1]["T-new"]["complete"] for a in v] for k, v in scores.items()}
    secondary = {k: b.aggregate(scores["spaced"], k + "-new")["complete"] for k in "LR"}
    for mode in ("block", "base"):
        delta = [a - z for a, z in zip(by_seed["spaced"], by_seed[mode], strict=True)]
        gain = sum(delta)
        won = sum(d > 0 for d in delta)
        yield (
            mode,
            gain,
            won,
            delta.count(0),
            sum(d < 0 for d in delta),
            min(secondary.values()),
            gain >= 660 and won >= 14 and min(secondary.values()) >= 2376,
        )
    for k, v in by_seed.items():
        reliable = sum(n >= 100 for n in v)
        yield k, reliable, reliable >= 16, min(v), max(v), *v


def describe(data):
    scores = verify(data)
    p.print_metrics(scores, data)
    for row in stats(scores):
        print(*row)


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
