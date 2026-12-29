"""Separate order-sensitive equality from identifying a role or carrying a value."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import permutations, product
from pathlib import Path

import dialog_roles as r
import dialog_word_binding as b
import dialog_word_names as n
import dialog_word_steps as w

SETUPS = ("reverse", "all", "stratified", "staged", "first", "last")
CLOCKS = ((2, 1), (1, 2))
ARMS = {f"{kind}-{ticks}": (kind, ticks, wait) for kind, (ticks, wait) in product(SETUPS, CLOCKS)}
CATEGORIES = ("reverse", "same-first", "same-last", "different")
WEIGHT = dict(zip(CATEGORIES, (12, 6, 6, 1), strict=True))


def example(a, u):
    return w.Case(a + "?" + u, "1." if a == u else "2.")


def panel(seed):
    groups = {}
    for part, words in (("train", r.BALANCED), ("novel", r.HELD)):
        names = n.names(seed, words)
        groups[part] = [[example(a, u) for u in names] for a in names]
    return groups


def contrasts(seed, kind):
    if kind not in SETUPS or kind == "staged":
        raise ValueError(f"unknown comparison {kind}")
    for a, u in permutations(n.names(seed, r.BALANCED), 2):
        c = n.relation(a, u)
        if (
            kind in ("reverse", "first", "last")
            and c != {"reverse": "reverse", "first": "same-first", "last": "same-last"}[kind]
        ):
            continue
        yield from [[example(a, a), example(a, u)]] * (WEIGHT[c] if kind == "stratified" else 1)


def batches(seed, kind):
    if kind == "staged":
        return b.batches_for(list(contrasts(seed, "reverse")), seed, "eq", 1224) + b.batches_for(
            list(contrasts(seed, "all")), seed, "eq", 1224
        )
    return b.batches_for(list(contrasts(seed, kind)), seed, "eq", 2448)


def settings(seed, arm):
    _, ticks, wait = ARMS[arm]
    return w.recipe(seed, 4, core=32, degree=24, ticks=ticks) + ["--response-wait", str(wait)]


def one(root, binary, arm, seed):
    return b.run_graph(
        root,
        binary,
        arm,
        seed,
        panel(seed),
        batches(seed, ARMS[arm][0]),
        settings(seed, arm),
        b.EPOCHS,
    )


def train(root, binary, jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(one, root, binary, a, s) for a, s in product(ARMS, b.SEEDS)]
        return {
            "version": 1,
            "engine": w.engines.digest(binary),
            "runs": [f.result() for f in futures],
        }


def metrics(groups, y):
    # To get credit for any foil, the identical spelling must also be accepted.
    active = Counter()
    for g in groups:
        a = g[0].prompt[:2]
        same = y[example(a, a).prompt] == "1."
        all_correct = True
        active["same"] += same
        for q in g:
            u = q.prompt[-2:]
            if a == u:
                continue
            c = n.relation(a, u)
            right = y[q.prompt] == "2."
            active[c + "_n"] += 1
            active[c] += same and right
            active[c + "_reject"] += right
            all_correct &= right
        active.update(anchors=1, complete=same and all_correct)
    return active


def verify(data):
    take = {}
    plans = {}
    for (arm, seed), run in zip(product(ARMS, b.SEEDS), data["runs"], strict=True):
        kind = ARMS[arm][0]
        if (seed, kind) not in plans:
            plans[seed, kind] = batches(seed, kind)
        g = panel(seed)
        stats = b.check_run(
            data, run, arm, seed, plans[seed, kind], settings(seed, arm), b.EPOCHS, g
        )
        for t, obs in zip(stats, run["observations"], strict=True):
            y = w.decode(obs, b.questions(g))
            for part, groups in g.items():
                values = metrics(groups, y)
                assert values["complete"] == t[part]["complete"]
                t[part] = values
        take.setdefault(arm, []).append(stats)
    return take


def describe(data):
    print(
        "arm epoch known same/complete/reverse, novel same/complete, paired reverse/same-first/same-last/different"
    )
    for mode, runs in verify(data).items():
        for i in (1, 3):
            a, x = (b.aggregate(runs, part, i) for part in ("train", "novel"))
            print(
                mode,
                i + 1,
                a["same"],
                a["complete"],
                a["reverse"],
                x["same"],
                x["complete"],
                *(x[k] for k in CATEGORIES),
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
