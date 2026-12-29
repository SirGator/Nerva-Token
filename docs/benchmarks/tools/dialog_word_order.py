"""Training order and cell timing on exactly the same examples."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, product
from pathlib import Path

import dialog_roles as r
import dialog_word_diversity as base
import dialog_word_steps as w

SEEDS = range(16542, 16546)
ARMS = {
    "base": {},
    "first": {},
    "second": {},
    "each": {},
    "each-shuffle": {},
    "singles": {},
    "ticks2": {"ticks": 2},
    "ticks3": {"ticks": 3},
    "ticks5": {"ticks": 5},
    "nomemory": {"memory": 0.0},
    "memory": {"memory": 0.8},
    "weak": {"gate": (-1, 4, -0.5)},
    "history": {"gate": (-4, 0, -0.5)},
    "current": {"gate": (0, 8, -0.5)},
    "late": {"gate": (4, 8, -0.5)},
    "low": {"rate": 0.002},
    "fast": {"rate": 0.01},
    "all-contacts": {"degree": 16},
    "plastic": {"plastic": True},
    "dense": {"core": 24, "degree": 24},
}


def matching(parts):
    mapping = {}

    def assign(k, seen):
        for q in parts[k]:
            t = q.prompt[1]
            if t in seen:
                continue
            seen.add(t)
            if t not in mapping or assign(mapping[t][0], seen):
                mapping[t] = (k, q)
                return True
        return False

    for k in range(len(parts)):
        if not assign(k, set()):
            raise ValueError("incomplete cover")
    return sorted(mapping.values())


def rearrange(templates, seed, order):
    if order not in ("first", "second", "each", "each-shuffle", "singles"):
        return templates
    names = [q for batch in templates for q in batch if len(q.prompt) == 3]
    inventory = sorted(set(names), key=lambda q: q.prompt)
    passes, remainder = divmod(len(names), len(inventory))
    assert not remainder and len(inventory) == 108 and set(Counter(names).values()) == {passes}

    def iterate():
        for i in range(passes):
            label = f"word-order/{i}"
            if order == "singles":
                yield from w.arrange(inventory, seed, label)
                continue
            j = int(order == "second")
            keys = w.arrange(base.ALPHABET, seed, label)
            parts = [
                w.arrange([q for q in inventory if q.prompt[j] == x], seed, label + x) for x in keys
            ]
            if order in ("first", "second"):
                yield from chain.from_iterable(parts)
            elif order == "each-shuffle":
                yield from chain.from_iterable(zip(*parts, strict=True))
            else:
                # A round gives each symbol one appearance at each position.
                # A maximal set of disjoint destinations is not enough. Keep
                # augmenting the matching until every row is represented.
                while parts[0]:
                    for k, q in matching(parts):
                        parts[k].remove(q)
                        yield q

    flow = iterate()
    batches = [
        tuple((next(flow) if len(q.prompt) == 3 else q) for q in batch) for batch in templates
    ]
    assert next(flow, None) is None
    return batches


def plan(arm, seed):
    return rearrange(base.batches(seed, "nine"), seed, arm)


def run(root, binary, arm, seed):
    return base.one(root, binary, arm, seed, plan(arm, seed), base.panel(seed, "nine"), ARMS[arm])


def train(root, binary, jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(run, root, binary, a, s) for a, s in product(ARMS, SEEDS)]
        return {
            "version": 1,
            "engine": w.engines.digest(binary),
            "runs": [f.result() for f in futures],
        }


def verify(data):
    take = {}
    counts = {}
    for (arm, seed), run in zip(product(ARMS, SEEDS), data["runs"], strict=True):
        assert (arm, seed) == (run["arm"], run["seed"])
        rows = plan(arm, seed)
        base.audit(seed, "nine", rows)
        bag = Counter(chain.from_iterable(rows))
        assert counts.setdefault(seed, bag) == bag
        stats = base.check(data, run, rows, base.panel(seed, "nine"), ARMS[arm])
        take.setdefault(arm, []).append(stats)
    return take


def describe(data):
    for arm, rows in verify(data).items():
        let, seen, new = [
            sum((x[-1][k] for x in rows), Counter()) for k in ("letters", "practice", "novel")
        ]
        print(
            arm,
            let["exact"],
            seen["exact"],
            seen["n"],
            new["first"],
            new["word"],
            new["exact"],
            new["complete"],
            [r[-1]["novel"]["complete"] for r in rows],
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
