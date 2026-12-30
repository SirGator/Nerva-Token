"""Does supervision of the final dot teach the network to stop comparing too early?"""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path

import dialog_word_delay_training as t

w, r, d = t.w, t.r, t.d
SCHEDULES = ("plain", "one", "two", "near", "within", "outer", "wide", "spread")
STRATEGIES = ("number", "late", "alternate")
ARMS = {f"{a}-{kind}": (a, kind) for a, kind in product(SCHEDULES, STRATEGIES)}


def shorten(seq, kind):
    if kind not in STRATEGIES or len(seq) != 2448:
        raise ValueError("invalid lesson")
    return [
        tuple(w.Case(q.prompt, q.answer[0]) for q in batch)
        if kind == "number" or (kind == "late" and i < 1224) or (kind == "alternate" and i % 2 == 0)
        else batch
        for i, batch in enumerate(seq)
    ]


def plan(seed, arm):
    name, strategy = ARMS[arm]
    groups, seq, settings = t.plan(seed, name)
    return groups, shorten(seq, strategy), settings


def train(root, binary, jobs):
    return t.train(root, binary, jobs, arms=ARMS, design=plan)


def summaries(source, keys, plans):
    observations = {}
    for (s, k), run in zip(product(t.SEEDS, keys), source["runs"], strict=True):
        groups, seq, opts = plans(s, k)
        d.b.check_run(source, run, k, s, seq, opts, d.b.EPOCHS, groups)
        for delay, cut, good, stats in d.outcomes(run, run["timed"], groups, first_only=True):
            if cut == "intact":
                observations[s, k, delay] = good, stats
    return observations


def verify(source, prior):
    if source["engine"] != prior["engine"]:
        raise ValueError("different binaries")
    out = summaries(source, ARMS, plan)
    out.update(summaries(prior, t.ARMS, t.plan))
    ref = {(v["seed"], v["arm"]): v for v in prior["runs"]}
    initial = {}
    for run in source["runs"]:
        name, kind = ARMS[run["arm"]]
        seed = run["seed"]
        if run["settings"] != ref[seed, name]["settings"]:
            raise ValueError("settings changed")
        if kind in ("number", "late"):
            key = (seed, name)
            stages = [x["sha256"] for x in run["observations"][:2]]
            if initial.setdefault(key, stages) != stages:
                raise ValueError("plain number trajectories differ before period practice")
    return out


def describe(source, prior):
    out = verify(source, prior)
    print("arm first[0,1,2,4,8] full[0,1,2,4,8] joint-first[0-2,0-4,0-8] dots[0,1,2,4,8]")
    for name in SCHEDULES:
        for k in (name, *(f"{name}-{v}" for v in STRATEGIES)):
            rows = {n: sum((out[s, k, n][1] for s in t.SEEDS), Counter()) for n in (0, 1, 2, 4, 8)}
            joint = [
                sum(
                    len(set.intersection(*(out[s, k, n][0] for n in range(upper + 1))))
                    for s in t.SEEDS
                )
                for upper in (2, 4, 8)
            ]
            print(
                k,
                *(v[f] for f in ("first", "complete") for v in rows.values()),
                *joint,
                *(v["first-dot"] for v in rows.values()),
            )
    costs = [x["timed"]["costs"] for x in source["runs"]]
    print("timeline cpu,KiB", sum(x["cpu_s"] for x in costs), max(x["peak_rss_kib"] for x in costs))
    w.costs(source["runs"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=3)
    a = cli.parse_args()
    if a.train:
        if not a.binary or a.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(a.archive, train(a.train, a.binary, a.jobs))
    describe(r.read(a.archive), r.read(a.archive.with_name("delay-training.json.gz")))
