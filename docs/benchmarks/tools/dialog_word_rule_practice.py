"""Vary the opportunity to switch within and between training sequences."""

import argparse
from itertools import chain, product
from pathlib import Path

import dialog_word_changing_rule as u

s, w, r = u.s, u.w, u.r
# Start with the same content and change only the timing/frequency of cues.
TAGS = ("short", "long")
PLANS = ("single", "paired", "mixed", "hold-first", "switch-first", "dense", "alternate")
MODELS = ("growth", "feedback")
ARMS = {
    f"{kind}-{tag}-{plan}": (kind, (tag, plan)) for tag, plan, kind in product(TAGS, PLANS, MODELS)
}


def width(tag):
    return {"short": 6, "long": 12}[tag]


def choose(mode, total, seed):
    # Half of all lessons have one cue, half have a second cue.
    block = [1] * (total // 2) + [2] * (total // 2)
    if mode == "single":
        return [1] * total
    if mode == "paired":
        return [2] * total
    if mode == "mixed":
        return w.arrange(block, seed, "hold-switch")
    if mode == "dense":
        return w.arrange([1, 2, 3] * (total // 3), seed, "hold-switch-repeat")
    raise ValueError(mode)


def schedules(seed, tag, plan, updates):
    n = width(tag)
    repetitions = n // 6
    m, extra = divmod(updates, repetitions)
    if extra or m % 6:
        raise ValueError("use complete balanced assignment blocks")
    counts = choose(plan, m, seed)
    for i, k in enumerate(counts):
        if k == 1:
            at = (0,)
            roles = ((0,), (1,), (1,), (0,))
        elif k == 2:
            at = (0, w.arrange(range(1, n), seed, f"rule-switch/{i // (n - 1)}")[i % (n - 1)])
            roles = ((0, 0), (1, 1), (0, 1), (1, 0))
        else:
            at = (0, *sorted(w.arrange(range(1, n), seed, f"three-cues/{i}")[:2]))
            a, b1 = w.arrange(u.POLICIES, seed, f"roles/{i}")[:2]
            roles = tuple((j, j ^ x, j ^ y) for x, y in (a, b1) for j in (0, 1))
        yield at, roles


def batches(seed, spec, updates=s.UPDATES):
    tag, plan = spec
    n = width(tag)
    # Three other presentations of the exact mixed plan, differing
    # only in which subset of complete batches comes first.
    if plan in ("hold-first", "switch-first", "alternate"):
        seq = batches(seed, (tag, "mixed"), updates)
        first = [g for g in seq if sum(len(q.prompt) == 4 for q in g) == 24 // n]
        second = [g for g in seq if sum(len(q.prompt) == 4 for q in g) == 48 // n]
        if len(first) != len(second) or len(first) * 2 != updates:
            raise ValueError("unbalanced order")
        if plan == "alternate":
            return list(chain.from_iterable(zip(first, second, strict=True)))
        return first + second if plan == "hold-first" else second + first
    words = s.inputs(seed, "distinct", updates // 2)
    seq = []
    for i, (at, roles) in enumerate(schedules(seed, tag, plan, updates)):
        items = words[i * n : (i + 1) * n]
        chunk = tuple(chain.from_iterable(u.turns(items, at, p) for p in roles))
        seq.extend(chunk[j : j + 24] for j in range(0, len(chunk), 24))
    return seq


def settings(seed, spec):
    tag, _ = spec[1]
    args = u.settings(seed, spec)
    args[args.index("--turns") + 1] = str(width(tag))
    return args


def train(root, binary, jobs, arms=ARMS, seeds=u.SEEDS):
    return u.train(root, binary, jobs, arms=arms, seeds=seeds, design=settings, series=batches)


def describe(source, arms=ARMS, seeds=u.SEEDS):
    return u.describe(source, arms, seeds, design=settings, series=batches)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=3)
    v = cli.parse_args()
    if v.train:
        if not v.binary or v.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(v.archive, train(v.train, v.binary, v.jobs))
    describe(r.read(v.archive))
