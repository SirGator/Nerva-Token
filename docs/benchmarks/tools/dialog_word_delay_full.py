"""Independent, equal-budget check at every delay from 0 to 64 and beyond."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import dialog_word_delay_onset as o
import dialog_word_delay_range as x

t, d, r, w = o.t, o.d, o.r, o.w
SEEDS = range(16848, 16868)
SPAN = tuple(range(65))
TIMES = (*SPAN, 65, 72, 80, 96, 128)
PLANS = {"wide": x.PLANS["wide"], "fixed": (22,)}
ARMS = {
    f"{clock}-{gate}": ("within", 2, intervals, 1)
    for (clock, intervals), gate in product(PLANS.items(), ("r10", "r8"))
}


def design(seed, arm):
    groups, seq, opts = t.setup(seed, ARMS[arm])
    i = opts.index("--cell-gate") + 1
    opts[i : i + 3] = map(str, x.SETUPS[arm.split("-")[1]])
    return groups, seq, opts


def one(root, binary, arm, seed):
    groups, seq, opts = design(seed, arm)
    run = d.b.run_graph(root, binary, arm, seed, groups, seq, opts, d.b.EPOCHS)
    run["timed"] = d.measure(run, root, binary)
    run["grid"] = o.probe(run, root, binary, (0,), TIMES)
    r.write(root / arm / str(seed) / "measurements.json.gz", run)
    return run


def train(root, binary, jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        fs = [pool.submit(one, root, binary, k, s) for s, k in product(SEEDS, ARMS)]
        return {"version": 1, "engine": w.engines.digest(binary), "runs": [q.result() for q in fs]}


def effect(a, b):
    if len(a) != len(SEEDS) or len(b) != len(SEEDS):
        raise ValueError("unmatched starts")
    delta = [i - j for i, j in zip(a, b, strict=True)]
    diff, wins = sum(delta), sum(v > 0 for v in delta)
    return diff, wins, delta.count(0), diff >= 48 and wins >= 12


def verify(data):
    subset = {"engine": data["engine"], "runs": [v["timed"] for v in data["runs"]]}
    by, across = d.describe(data, subset, seeds=SEEDS, arms=ARMS, plan=design)
    schedules = {}
    all_scores = {}
    for (s, k), v in zip(product(SEEDS, ARMS), data["runs"], strict=True):
        key = v["train"], v["plan"], t.budget(ARMS[k])
        if key != schedules.setdefault(s, key) or key[-1] != 1292544:
            raise ValueError("unmatched training")
        z = o.grid(v, v["grid"], (0,), TIMES)
        if any(z[0, n] != by[s, k, n, "intact"] for n in d.DELAYS):
            raise ValueError("inconsistent answers on overlapping clocks")
        all_scores[s, k] = z
    return all_scores, by, across


def describe(data):
    scores, by, across = verify(data)
    totals = {}
    for k, cfg in ARMS.items():
        seen = set(cfg[2])
        for name, delays in (
            ("train", seen),
            ("new", set(SPAN) - seen),
            ("all", SPAN),
            ("beyond", TIMES),
        ):
            a = [o.intersection(scores[s, k], (0,), delays) for s in SEEDS]
            counts = list(map(len, a))
            if name == "all":
                totals[k] = counts
            reciprocal = sum(sum(x[::-1] in g for x in g) // 2 for g in a)
            print("full", k, name, sum(counts), reciprocal, *counts)
        print("duration", k, *(sum(len(scores[s, k][0, n]) for s in SEEDS) for n in TIMES))
        for cut in d.CUTS:
            yes = sum(len(set.intersection(*(by[s, k, n, cut] for n in d.DELAYS))) for s in SEEDS)
            if cut == "intact" and yes != sum(across[k, 64]):
                raise ValueError("joint score mismatch")
            stable_overlap = sum(
                len(
                    o.intersection(scores[s, k], (0,), SPAN)
                    & set.intersection(*(by[s, k, n, cut] for n in d.DELAYS))
                )
                for s in SEEDS
            )
            print("subset", k, cut, yes, stable_overlap)
        for limit in TIMES[len(SPAN) - 1 :]:
            joint = sum(
                len(o.intersection(scores[s, k], (0,), [n for n in TIMES if n <= limit]))
                for s in SEEDS
            )
            print("through", k, limit, joint)
    primary = totals["wide-r10"]
    for k in ("wide-r8", "fixed-r10", "fixed-r8"):
        print("effect", k, *effect(primary, totals[k]))
    reliable = sum(m >= 6 for m in primary)
    print("reliability", sum(primary), reliable, sum(primary) >= 120 and reliable >= 16)
    cost = [v["grid"]["costs"] for v in data["runs"]]
    print("grid cpu,KiB", sum(v["cpu_s"] for v in cost), max(v["peak_rss_kib"] for v in cost))
    w.costs(data["runs"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=3)
    v = cli.parse_args()
    if v.train:
        if not v.binary or v.archive.exists():
            cli.error("specify --binary and a new archive")
        r.write(v.archive, train(v.train, v.binary, v.jobs))
    describe(r.read(v.archive))
