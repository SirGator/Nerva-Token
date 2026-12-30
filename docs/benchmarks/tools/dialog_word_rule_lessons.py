"""Separate acquisition of a German instruction from its use across several turns."""

import argparse
from itertools import chain, product
from pathlib import Path

import dialog_word_rule_german as x

s, w, r, EPOCHS = x.s, x.w, x.r, x.EPOCHS
scores, vocabulary = x.scores, x.vocabulary
SEEDS = x.SEEDS
PLANS = ("steps", "random", "jump", "interleave", "pairs", "four", "dense", "six")
ARMS = {f"{kind}-{plan}": (kind, plan) for plan, kind in product(PLANS, ("back4", "fast"))}


def syllabus(seed, plan, n=s.UPDATES):
    """Return pairs of (original lesson index, presented sequence length)."""
    if plan not in PLANS or n % 120:
        raise ValueError("use whole lesson blocks")
    if plan in ("steps", "random"):
        lengths = [1] * (n // 2) + [2] * (n // 6) + [4] * (n // 6) + [12] * (n // 6)
    elif plan in ("jump", "interleave"):
        lengths = [1] * (n // 2) + [12] * (n // 2)
    else:
        lengths = [{"pairs": 12, "four": 6, "dense": 12, "six": 6}[plan]] * n
    rows = list(enumerate(lengths))
    if plan == "random":
        return w.arrange(rows, seed, "deutsch/steps")
    if plan == "interleave":
        return list(chain.from_iterable(zip(rows[: n // 2], rows[n // 2 :], strict=True)))
    return rows


def lesson(seed, index, words, width, plan):
    # Match the two meanings at every position, including after a change of wording.
    # In "four" present the same six questions for all four phrasings.
    if width <= 1 or 12 % width:
        raise ValueError("use complete multi-turn branches")
    n = 4 if plan == "four" else 2
    pieces = []
    for j in range(0, 24 // n, width):
        row = words[j : j + width]
        if plan == "dense":
            at = tuple(range(width))
        else:
            # One mandatory initial directive, up to three later ones.
            count = index % (1 + width // 4)
            more = w.arrange(range(1, width), seed, f"deutsch/changes/{index}/{j}")
            at = (0, *sorted(more[:count]))
        base = [w.arrange(x.DIRECTIVES, seed, f"deutsch/cue/{index}/{j}/{k}")[0] for k in at]
        choices = [
            tuple((v ^ flip, k ^ bit) for v, k in base)
            for flip, bit in product(range(n // 2), range(2))
        ]
        for directives in choices:
            pieces.extend(x.trajectory(row, at, directives))
    if len(pieces) != 24:
        raise ValueError("incomplete practice")
    return tuple(pieces)


def batches(seed, plan, updates=s.UPDATES):
    singles = x.batches(seed, "single", updates)
    words = s.inputs(seed, "repeat", updates) if plan == "four" else None
    result = []
    for i, width in syllabus(seed, plan, updates):
        if width == 1:
            group = singles[i]
        else:
            row = (
                [q.prompt[-4:-1:2] for q in singles[i][:12]]
                if words is None
                else words[6 * i : 6 * (i + 1)]
            )
            group = lesson(seed, i, row, width, plan)
        result.append(group)
    return result


def settings(seed, spec):
    kind, plan = spec
    args = x.settings(seed, (kind, "mix"))
    lengths = [str(n) for _, n in syllabus(seed, plan)]
    args[args.index("--turns") + 1] = lengths[0] if len(set(lengths)) == 1 else ",".join(lengths)
    return args


def train(root, binary, jobs, arms=ARMS, seeds=SEEDS):
    return s.train_grid(root, binary, jobs, arms, seeds, settings, batches, x.one)


def describe(data):
    return x.describe(data, ARMS, SEEDS, settings, batches)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", default=3, type=int)
    v = cli.parse_args()
    if v.train:
        if not v.binary or v.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(v.archive, train(v.train, v.binary, v.jobs))
    describe(r.read(v.archive))
