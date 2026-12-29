"""Wait without a token between content and selector. Preserve every logit."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import dialog_role_density as density
import dialog_role_order as order
import dialog_role_check as check
import dialog_roles as r

SEEDS = range(16510, 16530)
UNSEEN = (0, 0, 4, 8, 12, 20, 22, 30)
SCHEDULES = {
    "zero": (0,)*8, "fixed": (12,)*8, "varied": (0, 0, 6, 6, 12, 24, 24, 24),
    "other": UNSEEN, "cells": UNSEEN,
}
CUTS = ("intact", "wait6", "wait24")


def options(name):
    mode, opts = density.options("H" if name == "cells" else "B")
    return mode, opts[:3] + ["--intervals", ",".join(map(str, SCHEDULES[name]))] + opts[3:]


def one(root, binary, name, seed):
    dest = root/name
    dest.mkdir(parents=True, exist_ok=True)
    mode, opts = options(name)
    kind = "balanced-" + check.permutation(seed)
    run = r.execute(dest, binary, seed, kind, mode, order.LONG, opts)
    path = dest/f"{kind}-{mode}-{seed}"/"pauses.tsv"
    run["pauses"] = r.curves(path)
    return run


def train(root, binary, jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(one, root, binary, name, seed) for name in SCHEDULES for seed in SEEDS]
        return dict(version=1, engine=r.engines.digest(binary), runs=[f.result() for f in futures])


def completed(tables, held):
    return sum(all(r.evaluate(table, (p,))["complete"] == 1 for table in tables) for p in held)


def check_schedule(log, name):
    assert len(log) == 640
    total = 0
    for i, row in enumerate(log):
        total += row["gap"]*36
        assert row["update"] == 120+3*(i+1) and row["silent_ticks"] == total
        if i % 8 == 7:
            assert sorted(x["gap"] for x in log[i-7:i+1]) == list(SCHEDULES[name])
    assert total == (0 if name == "zero" else 276480)


def verify(data):
    result, starts, clocks = {}, {}, {}
    for (name, seed), run in zip(r.product(SCHEDULES, SEEDS), data["runs"], strict=True):
        mode, opts = options(name)
        row = check.check(run, seed, mode, opts)
        check_schedule(run["pauses"], name)
        tables = r.index(run, order.LONG)
        if name != "cells":
            warmup = tables[120, "intact"]
            assert warmup == starts.setdefault(seed, warmup)
        if name in ("other", "cells"):
            assert clocks.setdefault(seed, run["pauses"]) == run["pauses"]
        for line in run["curve"]:
            assert (line["cells"], line["edges"]) == (32, 304)
            assert line["pruned"] == line["born"] == line["formed"] == 0
            assert r.math.isfinite(line["loss"]) and line["loss"] >= 0
        scores = [tables[2040, cut] for cut in CUTS]
        row["all"] = completed(scores, check.rename(r.HELD, seed))
        row["all_known"] = completed(scores, check.rename(r.BALANCED, seed))
        result.setdefault(name, []).append(row)
    return result


def describe(data):
    for name, rows in verify(data).items():
        n = [x["all"] for x in rows]
        print(name, sum(n), "starts", sum(s>=4 for s in n), "known", sum(x["all_known"] for x in rows), n)
        check.summarize(rows)
    order.costs(data["runs"])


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
        result = train(args.train, args.binary, args.jobs)
        verify(result)
        r.write(args.archive, result)
    describe(r.read(args.archive))
