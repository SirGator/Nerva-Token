"""Independent joint test across 22 free trajectories for each rotation and held word."""

import argparse
from collections import Counter
from pathlib import Path

import dialog_word_rule_retention as x

u, s, w, r = x.u, x.s, x.w, x.r
SEEDS = range(16948, 16968)
PRIMARY = "back4-mid-x2"
SHORT = "back4-mid-x1"
FEEDFORWARD = "growth-mid-x2"
FIXED = "back4-mid-fixed-x2"
STATIC = "back4-mid-static-x2"
LONG = "back4-mid-x3"
ARMS = {
    SHORT: ("back4", 1),
    PRIMARY: ("back4", 2),
    FEEDFORWARD: ("growth", 2),
    FIXED: ("fixed", 2),
    STATIC: ("static", 2),
    LONG: ("back4", 3),
}


def batches(seed, cycles):
    if cycles != 3:
        return x.batches(seed, cycles)
    seq = x.batches(seed, 2)
    seq += w.arrange(seq[: s.UPDATES], seed, "third-spacing")
    return seq


def settings(seed, spec):
    kind, n = spec
    base = kind if kind in ("growth", "back4") else "back4"
    a = x.settings(seed, ((base, "mid"), n))
    if kind == "fixed":
        a[8] = "fixed"
    elif kind == "static":
        a[a.index("--writes") + 1] = "0"
    elif kind != base:
        raise ValueError(kind)
    return a


def train(root, binary, jobs):
    return u.train(root, binary, jobs, arms=ARMS, seeds=SEEDS, design=settings, series=batches)


def families(seed, singles, multiples):
    # Age zero omits the second block of neutral questions. The first
    # three always identify the rotation, never the desired answer.
    counts = Counter()
    for (part, age), items, branches in singles:
        if part == "same" and age == 15:
            for i, branch in enumerate(branches):
                good = tuple(branch) == tuple(q.answer for q in s.trajectory(i, items))
                counts[items[0], items[-1], "single", i] = good
    for part, age, words, at, answers in multiples:
        if part == "neutral":
            for pair, branch in answers.items():
                good = tuple(branch) == tuple(q.answer for q in u.turns(words, at, pair))
                counts[words[0], words[-1], age, pair] = good
    expected = [("single", i) for i in range(2)] + [(a, p) for a in s.AGES for p in u.POLICIES]
    groups = {(x + x, y) for x in r.LETTERS for y in s.n.names(seed, r.HELD)}
    if len(groups) != 72 or set(counts) != {(x, y, a, p) for x, y in groups for a, p in expected}:
        raise ValueError("incomplete joint grid")
    return {g: sum(counts[*g, a, p] for a, p in expected) for g in groups}


def joint(run):
    seed = run["seed"]
    single = s.recover(run, run["sequence"], list(s.episodes(seed)))
    varied = u.recover(run, run["changes"])
    return sum(k == 22 for k in families(seed, single, varied).values())


def evaluate(by):
    total = sum((by[seed, PRIMARY] for seed in SEEDS), Counter())
    k = total["joint"]
    reliable = sum(by[seed, PRIMARY]["joint"] >= 54 for seed in SEEDS)
    m, e = total["all", 16], total["eight"]

    def test(arm, cut):
        changes = [by[seed, PRIMARY]["joint"] - by[seed, arm]["joint"] for seed in SEEDS]
        wins = sum(g > 0 for g in changes)
        return sum(changes), wins, sum(changes) >= cut and wins >= 14

    return {
        "primary": (k, reliable, k >= 1080 and reliable >= 14),
        "transfer": (m, e, m >= 2304 and e >= 576),
        "time": test(SHORT, 216),
        "feedback": test(FEEDFORWARD, 144),
    }


def describe(source):
    out = u.describe(source, ARMS, SEEDS, design=settings, series=batches)
    for v in source["runs"]:
        out[v["seed"], v["arm"]]["joint"] = joint(v)
    for name in ARMS:
        a = [out[seed, name]["joint"] for seed in SEEDS]
        print("joint", name, sum(a), sum(n >= 54 for n in a), *a)
    for tag, res in evaluate(out).items():
        print(tag, *res)
    return out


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
