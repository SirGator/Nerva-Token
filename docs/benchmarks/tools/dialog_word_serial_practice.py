"""Confirm repetition and transfer jointly under longer exposure on new graph seeds."""

import argparse
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import dialog_word_serial_duration as d

c, w = d.c, d.w
SEEDS = range(17061, 17081)
ARMS = ("plain", "joint")
REPEATS = 6
EPOCHS = c.v.EPOCHS * REPEATS


def saved(root, engine, arm, seed, resume):
    dest = root / arm / str(seed)
    if resume and dest.exists():
        r = c.r.read(dest / "measurements.json.gz")
        if (r["arm"], r["seed"], r["settings"]) != (
            arm,
            seed,
            d.settings(seed, arm, repeats=REPEATS)[0],
        ):
            raise ValueError("incompatible measurement")
        if w.engines.digest(dest / "model.nvt") != r["final"] or len(r["observations"]) != EPOCHS:
            raise ValueError("changed endpoint")
        for i, obs in enumerate(r["observations"], 1):
            if (
                obs["engine_sha256"] != w.engines.digest(engine)
                or w.engines.digest(dest / f"{i}.nvt") != obs["sha256"]
            ):
                raise ValueError("different engine or checkpoint")
        return r
    with tempfile.TemporaryDirectory(dir=root, prefix=".trial-") as tmp:
        result = d.one(Path(tmp), engine, arm, seed, repeats=REPEATS)
        working = Path(tmp) / arm / str(seed)
        c.r.write(working / "measurements.json.gz", result)
        dest.parent.mkdir(exist_ok=True)
        working.rename(dest)
        print("saved", arm, seed, flush=True)
        return result


def train(root, engine, jobs, resume):
    root.mkdir(exist_ok=resume)
    with ThreadPoolExecutor(jobs) as worker:
        tasks = [
            worker.submit(saved, root, engine, arm, seed, resume)
            for seed, arm in product(SEEDS, ARMS)
        ]
        return {
            "version": 1,
            "engine": w.engines.digest(engine),
            "runs": [f.result() for f in tasks],
        }


def verify(data):
    if data["version"] != 1:
        raise ValueError("unknown archive")
    rows = {a: [[] for _ in range(EPOCHS)] for a in ARMS}
    for (seed, arm), r in zip(product(SEEDS, ARMS), data["runs"], strict=True):
        if r["observations"][0]["engine_sha256"] != data["engine"]:
            raise ValueError("graph from a different runtime")
        d.review(data, r, seed, arm, rows, repeats=REPEATS)
    return rows


def repeats(row):
    return min(row["front"], row["outer"], row["back"])


def individual(row):
    return repeats(row) >= 24 and row["full"] >= 7


def criteria(rows):
    total = sum(rows, Counter())
    return (
        len(rows) == 20
        and repeats(total) >= 480
        and total["single"] + total["pair"] >= 684
        and total["triple"] >= 1140
        and total["full"] >= 140
        and sum(map(individual, rows)) >= 14
    )


def effect(joint, plain):
    delta = [a["outer"] - b["outer"] for a, b in zip(joint, plain, strict=True)]
    full = sum(a["full"] - b["full"] for a, b in zip(joint, plain, strict=True))
    wins = sum(v > 0 for v in delta)
    return delta, full, wins, len(joint) == 20 and sum(delta) >= 60 and wins >= 14 and full >= -10


def report(data):
    results = verify(data)
    for arm, epochs in results.items():
        print(arm, "outer", *[sum(e, Counter())["outer"] for e in epochs])
        for i in (3, 11, 21, 22, 23):
            row = epochs[i]
            n = sum(row, Counter())
            print(
                arm,
                (i + 1) * 1500,
                *[
                    n[k]
                    for k in (
                        "single",
                        "pair",
                        "triple",
                        "front",
                        "outer",
                        "back",
                        "same",
                        "novel",
                        "full",
                        "longer",
                    )
                ],
                sum(map(individual, row)),
                criteria(row),
            )
        print(
            arm, "last three", sum(all(map(individual, g)) for g in zip(*epochs[-3:], strict=True))
        )
    print("gain", *effect(results["joint"][-1], results["plain"][-1]))
    w.costs(data["runs"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=2)
    cli.add_argument("--resume-grid", action="store_true")
    args = cli.parse_args()
    if args.resume_grid and not args.train:
        cli.error("--resume-grid requires --train")
    if args.train:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        c.r.write(args.archive, train(args.train, args.binary, args.jobs, args.resume_grid))
    report(c.r.read(args.archive))
