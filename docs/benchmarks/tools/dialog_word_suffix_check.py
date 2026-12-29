"""Independent starts for late training on reversed suffixes."""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path

import dialog_word_order_paths as p
import dialog_word_suffix as x

m = x.m
r = x.r
SEEDS = range(16768, 16788)
ARMS = ("finish", "shuffle")


def train(root, binary, jobs):
    return x.train(root, binary, jobs, arms=ARMS, seeds=SEEDS)


def targets(names):
    for a in names:
        b = a[:2] + a[4:] + a[2:4]
        if b not in names:
            raise ValueError("unmatched swap")
        one = []
        for j in range(3):
            (c,) = [q for q in names if m.x.distance(a, q) == (j,)]
            one.append(c)
        for i in m.z.CATEGORY:
            yield [m.h.hint(k, a, i) for k in (a, b, *one)]


def paired(names, choices, y):
    correct = {k: set() for k in ("match", "end", "first", "middle", "last", "all")}
    for j, qs in enumerate(choices):
        ok = [y[q.prompt] == q.answer for q in qs]
        for k, hit in zip(correct, (*ok, all(ok)), strict=True):
            if ok[0] and hit:
                correct[k].add(j)
    if len(choices) != 2 * len(names):
        raise ValueError("missing anchors")
    return correct


def scores(run, engine, names):
    _, _, wait, code = p.settings(run)
    qs = m.n.probes(names)
    comparisons = list(targets(names))
    return [
        paired(names, comparisons, m.t.decode(obs, code, qs, engine, wait))
        for obs in run["observations"]
    ]


def summarize(data, rows):
    totals = Counter()
    for (s, k), run in zip(product(SEEDS, ARMS), data["runs"], strict=True):
        a = scores(run, data["engine"], m.words(s)[1])
        for j, sets in enumerate(a, 1):
            d = rows[s, k][j - 1][1]
            assert d["matched"] == len(sets["match"])
            for name, ids in sets.items():
                totals[k, j, name] += len(ids)
                if j == 4:
                    totals[k, 4, name, "loss"] += len(a[1][name] - ids)
                    totals[k, 4, name, "new"] += len(ids - a[1][name])
                    totals[s, k, name] = len(ids)
            totals[k, j, "complete"] += d["joint"]
    return totals


def describe(data):
    if tuple(data["arms"]) != ARMS or tuple(data["seeds"]) != tuple(SEEDS):
        raise ValueError("incomplete confirmation")
    totals = summarize(data, x.verify(data))
    print("seed end-finish end-shuffle all-finish all-shuffle")
    for s in SEEDS:
        print(s, *(totals[s, k, n] for n, k in product(("end", "all"), ARMS)))
    tests = ("match", "end", "first", "middle", "last", "all")
    print("arm epoch", *tests, "complete")
    for k in ARMS:
        for j in range(1, 5):
            print(k, j, *(totals[k, j, name] for name in (*tests, "complete")))
        for kind in ("loss", "new"):
            print(k, kind, *(totals[k, 4, name, kind] for name in tests))
            for name in tests:
                assert (
                    totals[k, 4, name] - totals[k, 2, name]
                    == totals[k, 4, name, "new"] - totals[k, 4, name, "loss"]
                )
    for name in ("end", "all"):
        diffs = [totals[s, "finish", name] - totals[s, "shuffle", name] for s in SEEDS]
        wins = sum(d > 0 for d in diffs)
        stable = sum(totals[s, "finish", name] >= 86 for s in SEEDS)
        print(
            name,
            sum(diffs),
            wins,
            diffs.count(0),
            stable,
            "passes",
            sum(diffs) >= 384 and wins >= 14,
            "stable",
            stable >= 16,
        )
    m.w.costs(data["runs"])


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
