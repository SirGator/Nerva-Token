"""Vary experience with partners and hold each character frequency exactly constant."""

import argparse
import functools
import operator
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, product
from pathlib import Path

import dialog_role_check as split
import dialog_roles as r
import dialog_word_steps as w

ALPHABET = "ABCDEFGHIJKL"
SYMBOLS = ALPHABET + "12?|."
ARMS = ("local", "cross", "three", "six", "nine", "self", "all", "wide")
SEEDS = range(16542, 16548)
EPOCHS = 5
STEPS = 324
DEGREE = {"local": 3, "cross": 3, "three": 3, "six": 6, "nine": 9, "self": 4, "all": 10, "wide": 9}


def pairs(seed, arm):
    left = split.permutation(seed)
    right = "".join(sorted(ALPHABET[6:], key=lambda c: w.sha(f"word-steps/b/{seed}/{c}")))
    rename = lambda pairs, group: [p.translate(str.maketrans(r.LETTERS, group)) for p in pairs]
    groups = [left, right]
    base = functools.reduce(operator.iadd, [rename(r.BALANCED, g) for g in groups], [])
    held = functools.reduce(operator.iadd, [rename(r.HELD, g) for g in groups], [])
    meet = [[a + right[(i + k) % 6] for i, a in enumerate(left)] for k in range(6)]
    links = list(chain.from_iterable(meet))
    # Three remains degree three, one original and two additional neighbours.
    local = rename(r.LITERAL, left) + rename(r.LITERAL, right)
    known = {
        "local": base,
        "cross": links[:18],
        "three": local + links[:12],
        "six": base + links[:18],
        "nine": base + links,
        "self": base,
        "all": base + links,
        "wide": base + links,
    }[arm]
    assert set(r.orientations(known)).isdisjoint(r.orientations(held))
    assert len(set(r.orientations(known))) == 2 * len(known)
    return known, held


def practice(seed, arm):
    known, _ = pairs(seed, arm)
    groups = [[w.Case(s + "?", s + ".") for s in (p, p[::-1])] for p in known]
    if arm in ("self", "all"):
        groups += [
            [w.Case(c + c + "?", c + c + ".") for c in ALPHABET[i : i + 2]] for i in range(0, 12, 2)
        ]
    return groups


def batches(seed, arm, epochs=EPOCHS):
    groups = practice(seed, arm)
    steps = epochs * STEPS
    # In each group of three updates, one has 12 single characters and
    # 12 names. The other two have 24 names. Whole pairs stay together.
    n, rem = divmod(20 * steps, 2 * len(groups))
    assert not rem
    stream = (q for t in range(n) for g in w.arrange(groups, seed, f"diversity/{t}") for q in g)
    letters = [w.Case(c + "?", c + ".") for c in ALPHABET]
    rows = []
    for i in range(steps):
        part = letters if i % 3 == 0 else []
        rows.append(tuple(part + [next(stream) for _ in range(24 - len(part))]))
    assert next(stream, None) is None
    return rows


def panel(seed, arm):
    _, held = pairs(seed, arm)
    return {
        "letters": [[w.Case(c + "?", c + ".")] for c in ALPHABET],
        "practice": practice(seed, arm),
        "novel": [[w.Case(s + "?", s + ".") for s in (p, p[::-1])] for p in held],
    }


def settings(arm):
    return {"core": 32, "degree": 24} if arm == "wide" else {}


def run(root, binary, arm, seed):
    return one(root, binary, arm, seed, batches(seed, arm), panel(seed, arm), settings(arm))


def one(root, binary, arm, seed, groups, test, params, epochs=EPOCHS, alphabet=SYMBOLS):
    target = root / arm / str(seed)
    args = w.recipe(seed, epochs, alphabet=alphabet, **params)
    record = w.execute(target, binary, groups, epochs, args)
    cases = [q for part in test.values() for g in part for q in g]
    obs = []
    for epoch in range(1, epochs + 1):
        path, stats = w.freeze(binary, target, epoch)
        obs.append(dict(**w.predict(binary, path, cases, alphabet), freeze=stats))
    assert obs[-1]["sha256"] == record["final"]
    return dict(arm=arm, seed=seed, **record, observations=obs)


def train(root, binary, jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(run, root, binary, a, s) for a, s in product(ARMS, SEEDS)]
        return {
            "version": 1,
            "engine": w.engines.digest(binary),
            "runs": [f.result() for f in futures],
        }


def audit(seed, arm, groups):
    names = Counter(q.prompt[:-1] for q in chain.from_iterable(groups) if q.limit == 3)
    singles = Counter(q.prompt[0] for q in chain.from_iterable(groups) if q.limit == 2)
    assert len(names) == 12 * DEGREE[arm]
    assert set(names.values()) == {2700 // DEGREE[arm]}
    assert singles == Counter({c: 540 for c in ALPHABET})
    assert not set(names).intersection(r.orientations(pairs(seed, arm)[1]))
    for i in (0, 1):
        assert Counter(s[i] for s in names.elements()) == Counter({c: 2700 for c in ALPHABET})


def check(data, run, groups, test, params, epochs=EPOCHS, alphabet=SYMBOLS):
    text, plan = w.prepare(groups, epochs)
    assert [w.sha(text), w.sha(plan)] == [run["train"], run["plan"]]
    assert all(obs["engine_sha256"] == data["engine"] for obs in run["observations"])
    assert len(run["observations"]) == epochs and run["final"] == run["observations"][-1]["sha256"]
    assert run["settings"] == w.recipe(run["seed"], epochs, alphabet=alphabet, **params)
    last = run["curve"][-1]
    assert int(last["targets"]) == sum(q.limit for q in chain.from_iterable(groups))
    assert int(last["transitions"]) == sum(
        len(q.prompt) + q.limit - 1 for q in chain.from_iterable(groups)
    )
    assert int(last["update"]) == len(groups)
    cases = [q for part in test.values() for g in part for q in g]
    rows = []
    for obs in run["observations"]:
        output = w.decode(obs, cases, alphabet)
        assert len(output) == len(cases)
        rows.append({k: w.score(part, output) for k, part in test.items()})
    return rows


def verify(data):
    take = {}
    for (arm, seed), run in zip(product(ARMS, SEEDS), data["runs"], strict=True):
        assert (arm, seed) == (run["arm"], run["seed"])
        rows = batches(seed, arm)
        audit(seed, arm, rows)
        stats = check(data, run, rows, panel(seed, arm), settings(arm))
        take.setdefault(arm, []).append(stats)
    return take


def describe(data):
    for arm, rows in verify(data).items():
        print(arm)
        for i, col in enumerate(zip(*rows, strict=True)):
            let, seen, new = [
                sum((x[k] for x in col), Counter()) for k in ("letters", "practice", "novel")
            ]
            print(
                i + 1,
                let["exact"],
                seen["exact"],
                seen["n"],
                new["first"],
                new["word"],
                new["exact"],
                new["complete"],
                [r["novel"]["complete"] for r in col],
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
