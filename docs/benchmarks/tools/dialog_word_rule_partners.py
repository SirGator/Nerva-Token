"""Compare verbal and ordinal cue supervision with identical German dialogue trajectories."""

import argparse
from itertools import product
from pathlib import Path

import dialog_word_rule_axis_check as q

a, x, r = q.a, q.x, q.r
SEEDS = range(17008, 17028)
VERB = (0, 1, 2, 3)
RANK = (0, 2, 1, 3)
SCHEDULE = {"plain": (), "verb": (VERB,), "rank": (RANK,), "both": (VERB, RANK)}
ARMS = {name: (name, "verb") for name in SCHEDULE}


def settings(seed, spec):
    name, order = spec
    if order != "verb":
        raise ValueError("fixed physical dialogue order required")
    schedule = SCHEDULE[name]
    args = a.settings(seed, ("contrast" if schedule else "plain", order))
    if schedule:
        args += ["--contrast-order", "/".join(",".join(map(str, row)) for row in schedule)]
    return args


def mass(batch, width, order):
    if len(batch) != 24 or len(batch) % (4 * width) or sorted(order) != list(range(4)):
        raise ValueError("invalid physical block or comparison")
    n = 0
    for start in range(0, len(batch), 4 * width):
        for i, j in zip(order[::2], order[1::2], strict=True):
            for turn in range(width):
                left, right = (batch[start + idx * width + turn] for idx in (i, j))
                if left.prompt[-4:] != right.prompt[-4:]:
                    raise ValueError("unequal contents")
                if left.prompt != right.prompt:
                    u, v = left.prompt.split(), right.prompt.split()
                    diffs = [k for k, (a1, a2) in enumerate(zip(u, v, strict=True)) if a1 != a2]
                    if diffs != [0 if order == VERB else 2]:
                        raise ValueError("comparison changes the wrong cue")
                if (left.answer != right.answer) != (left.prompt[-4] != left.prompt[-2]):
                    raise ValueError("unexpected label mismatch")
                n += left.answer != right.answer
    return n


def train(root, binary, jobs, resume=False):
    return x.train_cached(root, binary, jobs, ARMS, SEEDS, settings, a.batches, resume)


def evaluate(by, seeds=SEEDS):
    def contrast(treat, ref, metric, delta):
        changes = [by[s, treat][metric] - by[s, ref][metric] for s in seeds]
        wins = sum(d > 0 for d in changes)
        return sum(changes), wins, changes.count(0), sum(changes) >= delta and wins >= 14

    def absolute(name):
        counts = [by[s, name]["joint"] for s in seeds]
        n = sum(v >= 54 for v in counts)
        rows = sum(by[s, name][q.ROWS] for s in seeds)
        simple = sum(by[s, name][q.SINGLE] for s in seeds)
        return (
            sum(counts),
            n,
            rows,
            simple,
            sum(counts) >= 1080 and n >= 14 and rows >= 2304 and simple >= 216,
        )

    return {
        **{name: absolute(name) for name in ARMS},
        "verb-plain": contrast("verb", "plain", "joint", 216),
        "verb-rank": contrast("verb", "rank", "joint", 144),
        "both-plain": contrast("both", "plain", q.ROWS, 576),
    }


def describe(data):
    by = x.describe(data, ARMS, SEEDS, settings, a.batches)
    previous = None
    for run in data["runs"]:
        seed, name = run["seed"], run["arm"]
        key = run["train"], run["plan"], run["lexicon"], run["counts"]
        if previous != seed:
            rows = a.batches(seed, "verb")
            widths = a.widths(seed)
            previous = seed
            identity = key
            for batch, width in zip(rows, widths, strict=True):
                if mass(batch, width, VERB) != mass(batch, width, RANK):
                    raise ValueError("different assignment counts")
        if key != identity:
            raise ValueError("physical data sequence or port frequencies changed")
        extra = a.verify_mass(run, "contrast" if SCHEDULE[name] else "plain", rows, widths)
        if extra != (19440 if SCHEDULE[name] else 0):
            raise ValueError("wrong comparison weight")
    for seed in SEEDS:
        print(
            "graph",
            seed,
            *(by[seed, name][field] for name, field in product(ARMS, ("joint", q.ROWS, q.SINGLE))),
        )
    for label, result in evaluate(by).items():
        print("result", label, *result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--resume-grid", action="store_true")
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", default=4, type=int)
    args = cli.parse_args()
    if args.resume_grid and not args.train:
        cli.error("--resume-grid requires --train")
    if args.train:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(args.archive, train(args.train, args.binary, args.jobs, args.resume_grid))
    describe(r.read(args.archive))
