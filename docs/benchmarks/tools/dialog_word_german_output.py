"""Separate name choice, spelling and effort on close names in the German task."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, permutations, product
from pathlib import Path

import dialog_roles as r
import dialog_word_binding as b
import dialog_word_german as g
import dialog_word_names as n
import dialog_word_steps as w

# The first answer is always at least three ticks after the last input.
MODES = ("initial", "short", "focus", "no-write", "grow")
ARMS = {f"{kind}-{ticks}": (kind, ticks) for kind, ticks in product(MODES, (1, 2))}
EPOCHS = g.EPOCHS


def labels(kind):
    if kind == "initial":
        return {k: x[0] for k, x in g.VERB.items()}
    if kind == "short":
        return {k: x[0] + "." for k, x in g.VERB.items()}
    return g.VERB


def content(seed, arm):
    kind, _ticks = ARMS[arm]
    words = g.content(seed, "german")
    if kind not in ("initial", "short"):
        return words
    code = dict(zip(g.VERB.values(), labels(kind).values(), strict=True))
    code["......"] = "." * len(code["bellt."])
    return {
        k: [[w.Case(q.prompt, code[q.answer]) for q in block] for block in blocks]
        for k, blocks in words.items()
    }


def subgroups(blocks, seed, pairs):
    groups = {}
    for group, (a, z) in zip(blocks, permutations(n.names(seed, pairs), 2), strict=True):
        groups.setdefault(n.relation(a, z), []).append(group)
    return groups


def training(seed, arm, items):
    seq = g.training(seed, "german", items)
    if ARMS[arm][0] != "focus":
        return seq
    # Leave the first half unchanged. In the last half replace every
    # third update with additional examples differing in one syllable.
    sets = subgroups(items["train"], seed, r.BALANCED)
    specific = [
        b.batches_for(sets[k], seed, "focus/" + k, 408) for k in ("same-first", "same-last")
    ]
    hard = iter(v for pair in zip(*specific, strict=True) for v in pair)
    uniform = iter(seq[2448 : 2448 + 1632])
    return seq[:2448] + [next(hard if i % 3 == 2 else uniform) for i in range(2448)]


def settings(seed, arm):
    kind, ticks = ARMS[arm]
    return w.recipe(
        seed,
        EPOCHS,
        core=32,
        degree=24,
        ticks=ticks,
        alphabet=g.ALPHABET,
        plastic=kind == "grow",
        writes=0 if kind == "no-write" else 0.65,
    ) + ["--response-wait", str(3 - ticks)]


def one(root, binary, arm, seed):
    items = content(seed, arm)
    return b.run_graph(
        root,
        binary,
        arm,
        seed,
        g.panel(items),
        training(seed, arm, items),
        settings(seed, arm),
        EPOCHS,
        g.ALPHABET,
    )


def train(root, binary, jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(one, root, binary, a, s) for s, a in product(b.SEEDS, ARMS)]
        return {
            "version": 1,
            "engine": w.engines.digest(binary),
            "runs": [f.result() for f in futures],
        }


def verify(data):
    rows = g.verify_study(data, ARMS, content, training, settings, lambda arm: labels(ARMS[arm][0]))
    refs = {}
    for run in data["runs"]:
        kind, _ticks = ARMS[run["arm"]]
        seed = run["seed"]
        if kind in ("focus", "no-write", "grow"):
            samples = content(seed, run["arm"])
            seq = training(seed, run["arm"], samples)
            ref = g.training(seed, "german", samples)
            assert seq[:2448] == ref[:2448]
            if kind == "focus":
                occur = Counter(chain.from_iterable(seq[2448:]))
                assert Counter(occur.values()) == {16: 234 * 8, 50: 72 * 8}
            else:
                assert seq == ref
        else:
            assert refs.setdefault((seed, kind), run["train"]) == run["train"]
        assert int(run["curve"][-1]["targets"]) == len(labels(kind)["1"]) * 117504
    return rows


def describe(data):
    g.print_metrics(verify(data), data)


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
