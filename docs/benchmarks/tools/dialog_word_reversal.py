"""Can practice separating AB from BA preserve order in name-to-value assignments?"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import permutations, product
from pathlib import Path

import dialog_roles as r
import dialog_word_binding as b
import dialog_word_names as n
import dialog_word_steps as w

# Each letter is 612 updates. The labels here only select the training set.
# X full conflicts, R reversed conflicts, S shared character conflicts.
# U all assignments, V all assignments on reversals.
# L and P locate names, respectively on all pairs and on reversals.
PLANS = {
    "early": ("RXUU", "bind", "pause"),
    "mixed-first": ("RXUU", "bind", "pause"),
    "mixed-all": ("RXUU", "bind", "pause"),
    "late": ("XRUU", "bind", "pause"),
    "exclusive": ("RRUU", "bind", "pause"),
    "repeat": ("RXVU", "bind", "pause"),
    "close": ("RSUU", "bind", "pause"),
    "locate": ("PLLL", "locate", "pause"),
    "locate-balanced": ("PLPL", "locate", "pause"),
    "position-first": ("PXUU", "bind", "pause"),
    "growth": ("RXUU", "bind", "growth"),
    "longer": ("RXUU", "bind", "longer"),
}


def batches(seed, arm):
    codes = PLANS[arm][0]
    pairs = list(permutations(n.names(seed, r.BALANCED), 2))
    seq = []
    for i, code in enumerate(codes):
        items = []
        for a, v in pairs:
            category = n.relation(a, v)
            if code in "RVP" and category != "reverse":
                continue
            if code == "S" and not category.startswith("same-"):
                continue
            g = n.make_group(a, v, "|", "?", "locate" if code in "LP" else "bind")
            items.append(g[2:6] if code in "XRS" else g)
        seq += b.batches_for(items, seed, f"order/{code}/{codes[:i].count(code)}", 612)
    if arm == "mixed-first":
        return w.arrange(seq[:1224], seed, "half") + seq[1224:]
    if arm == "mixed-all":
        return w.arrange(seq, seed, "full")
    return seq


def panels(seed, arm):
    return n.panels(seed, "normal" if PLANS[arm][1] == "bind" else "locate")


def one(root, binary, arm, seed):
    return b.run_graph(
        root,
        binary,
        arm,
        seed,
        panels(seed, arm),
        batches(seed, arm),
        b.recipe(seed, PLANS[arm][2]),
        b.EPOCHS,
    )


def train(root, binary, jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(one, root, binary, a, s) for a, s in product(PLANS, b.SEEDS)]
        return {
            "version": 1,
            "engine": w.engines.digest(binary),
            "runs": [f.result() for f in futures],
        }


def strata(groups, seed, part):
    result = {}
    pairs = r.HELD if part == "novel" else r.BALANCED
    for g, (a, z) in zip(groups[part], permutations(n.names(seed, pairs), 2), strict=True):
        result.setdefault(n.relation(a, z), []).append(g)
    return result


def detail(stats, obs, groups, seed):
    sub = {p: strata(groups, seed, p) for p in groups}
    questions = b.questions(groups)
    for row, d in zip(stats, obs, strict=True):
        y = w.decode(d, questions)
        for part, segments in sub.items():
            for k, items in segments.items():
                row[part + "-" + k] = b.diagnostics(items, y)


def verify(data):
    take = {}
    controls = {}
    for (arm, seed), run in zip(product(PLANS, b.SEEDS), data["runs"], strict=True):
        training = batches(seed, arm)
        if arm in ("early", "mixed-first", "mixed-all", "late"):
            budget = Counter(training)
            assert controls.setdefault(seed, budget) == budget
        groups = panels(seed, arm)
        stats = b.check_run(
            data, run, arm, seed, training, b.recipe(seed, PLANS[arm][2]), b.EPOCHS, groups
        )
        detail(stats, run["observations"], groups, seed)
        take.setdefault(arm, []).append(stats)
    return take


def describe(data):
    print(
        "arm epoch train exact+groups, new exact+groups, reversed conflicts, train and held reversed groups"
    )
    for mode, runs in verify(data).items():
        for i in range(4):
            a, x, s, t = (
                b.aggregate(runs, part, i)
                for part in ("train", "novel", "train-reverse", "novel-reverse")
            )
            print(
                mode,
                i + 1,
                a["exact"],
                a["complete"],
                x["exact"],
                x["complete"],
                s["first_conflict"] + s["second_conflict"],
                t["first_conflict"] + t["second_conflict"],
                s["complete"],
                t["complete"],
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
