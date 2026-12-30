"""Prolong only the last training phase. Require identical first four exports."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import dialog_word_serial_separate as m

c, w, b = m.c, m.c.w, m.c.b
BASE = m.m.BASE.with_name("serial-separate.json.gz")
ARMS = ("plain", "joint", "separate")
REPEATS = 3
EPOCHS = c.v.EPOCHS * REPEATS


def settings(seed, arm, *, repeats=REPEATS):
    if arm not in ARMS:
        raise ValueError("unrecognized extension")
    args, wait = c.settings(seed, "plain") if arm == "plain" else m.settings(seed, arm)
    args[0] = str(c.v.EPOCHS * repeats)
    return args + ["--phase-ends", "1500", "3000"], wait


def prefix(run, earlier):
    if run["seed"] != earlier["seed"] or run["arm"] != earlier["arm"]:
        raise ValueError("different earlier training")
    last = earlier["observations"]
    if len(last) != 4 or any(
        a[k] != b[k]
        for a, b in zip(run["observations"][:4], last, strict=True)
        for k in ("sha256", "outputs")
    ):
        raise ValueError("changed first four checkpoints")


def one(root, engine, arm, seed, *, repeats=REPEATS):
    p = c.h.partitions(seed)
    plan = c.program(seed, p) * repeats
    args, wait = settings(seed, arm, repeats=repeats)
    return b.run_graph(
        root, engine, arm, seed, c.h.pool(p), plan, args, c.v.EPOCHS * repeats, input_wait=wait
    )


def train(root, engine, jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as worker:
        tasks = [
            worker.submit(one, root, engine, arm, seed) for seed, arm in product(c.s.SEEDS, ARMS)
        ]
        return {
            "version": 1,
            "engine": w.engines.digest(engine),
            "runs": [f.result() for f in tasks],
        }


def review(data, run, seed, arm, results, *, repeats=REPEATS):
    parts = c.h.partitions(seed)
    groups = c.h.pool(parts)
    batches = c.program(seed, parts) * repeats
    args, wait = settings(seed, arm, repeats=repeats)
    b.check_run(data, run, arm, seed, batches, args, c.v.EPOCHS * repeats, groups, input_wait=wait)
    c.check_mass(run, batches, "plain" if arm == "plain" else "outer", repeats=repeats)
    for row in run["curve"]:
        step = int(row["update"])
        phase = "Development" if step <= 1500 else "Consolidation" if step <= 3000 else "FineTuning"
        if phase != row["phase"]:
            raise ValueError("changed phase schedule")
    for table, obs in zip(results[arm], run["observations"], strict=True):
        y = w.decode(obs, b.questions(groups))
        table.append(c.v.x.row({k: c.s.score(g, y) for k, g in parts.items()}))


def verify(data):
    if data["version"] != 1:
        raise ValueError("unexpected archive")
    base = {(q["seed"], q["arm"]): q for file in (m.m.BASE, BASE) for q in c.r.read(file)["runs"]}
    results = {arm: [[] for _ in range(EPOCHS)] for arm in ARMS}
    for (seed, arm), run in zip(product(c.s.SEEDS, ARMS), data["runs"], strict=True):
        prefix(run, base[seed, arm])
        review(data, run, seed, arm, results)
    return results


def report(data):
    results = verify(data)
    c.describe(results)
    for arm, stages in results.items():
        print(arm, "change", *c.effect(stages[-1], stages[3]))
        print(arm, "last three", *[c.v.a.candidate(sum(rows, Counter())) for rows in stages[-3:]])
        print(arm, "final by seed", *[r["outer"] for r in stages[-1]])
    w.costs(data["runs"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=2)
    args = cli.parse_args()
    if args.train:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        c.r.write(args.archive, train(args.train, args.binary, args.jobs))
    report(c.r.read(args.archive))
