"""Does practicing a subtask unlock composition with the same input and output ports?"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, product
from pathlib import Path

import dialog_roles as r
import dialog_word_binding as b
import dialog_word_steps as w

# Fractions of an epoch use 60 updates, exactly 10 complete training passes.
# X marks conflicting assignments. U marks independent assignments.
# L asks the position on the same histories. O supplies the position.
# M uses shorter queries for the match. The labels are never input flags.
ORDERS = {
    "uniform": ("U" * 9,) * 4,
    "early": ("X" * 9, "U" * 9, "U" * 9, "U" * 9),
    "late": ("U" * 9, "U" * 9, "U" * 9, "X" * 9),
    "mixed": ("XUUUXUUUX", "UUUXUUUXU", "UUXUUUXUU", "UXUUUXUUU"),
    "fade": ("X" * 9, "XUXUXUXUX", "UUXUUXUUX", "U" * 9),
    "strong": ("X" * 9, "X" * 9, "U" * 9, "U" * 9),
    "locate": ("L" * 9, "U" * 9, "U" * 9, "U" * 9),
    "ordinal": ("O" * 9, "U" * 9, "U" * 9, "U" * 9),
    "match": ("M" * 9, "U" * 9, "U" * 9, "U" * 9),
}
NAMES = {"U": "bind", "X": "contrast", "L": "locate", "O": "ordinal", "M": "match"}


def batches(seed, mode):
    codes = "".join(ORDERS[mode])
    counts = Counter(codes)
    cycles = {}
    for key, n in counts.items():
        data = b.blocks(seed, NAMES[key], r.BALANCED)
        if key == "X":
            data = [g[2:6] for g in data]
        cycles[key] = iter(b.batches_for(data, seed, "binding", n * 60))
    result = [next(cycles[k]) for k in codes for _ in range(60)]
    assert len(result) == 2160 and all(next(seq, None) is None for seq in cycles.values())
    if mode == "mixed":
        result = w.arrange(result, seed, "mix-contrasts")
    return result


def one(root, binary, mode, seed):
    return b.run_graph(
        root,
        binary,
        mode,
        seed,
        b.panels(seed, "bind"),
        batches(seed, mode),
        b.recipe(seed, "pause"),
        b.EPOCHS,
    )


def train(root, binary, jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(one, root, binary, a, s) for a, s in product(ORDERS, b.SEEDS)]
        return {
            "version": 1,
            "engine": w.engines.digest(binary),
            "runs": [f.result() for f in futures],
        }


def verify(data):
    take = {}
    controls = {}
    for (mode, seed), run in zip(product(ORDERS, b.SEEDS), data["runs"], strict=True):
        training = batches(seed, mode)
        if mode in ("early", "late", "mixed"):
            budget = Counter(chain.from_iterable(training))
            assert controls.setdefault(seed, budget) == budget
        stats = b.check_run(
            data,
            run,
            mode,
            seed,
            training,
            b.recipe(seed, "pause"),
            b.EPOCHS,
            b.panels(seed, "bind"),
        )
        take.setdefault(mode, []).append(stats)
    return take


def describe(data):
    print("mode, epoch, train hits and complete, novel hits and complete, conflicts 1/2, unchanged")
    for mode, runs in verify(data).items():
        for i in range(b.EPOCHS):
            a, c = (b.aggregate(runs, part, i) for part in ("train", "novel"))
            print(
                mode,
                i + 1,
                a["exact"],
                a["complete"],
                c["exact"],
                c["complete"],
                c["first_conflict"],
                c["second_conflict"],
                c["unchanged"],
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
