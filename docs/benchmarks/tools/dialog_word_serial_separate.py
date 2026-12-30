"""Separate each side of a supervised contrast at the same total weight."""

import argparse
from itertools import chain
from pathlib import Path

import dialog_word_serial_contrast as c
import dialog_word_serial_margins as m

ARMS = {
    "joint": ("assignment", 2, 4),
    "separate": ("separate", 2, 4),
    "joint-full": ("assignment", 3, 1),
    "separate-full": ("separate", 3, 1),
}


def settings(seed, arm):
    args, wait = c.settings(seed, "outer")
    loss, length, weight = ARMS[arm]
    i = args.index("--contrast-prefix")
    args[i + 1 : i + 3] = [str(length), str(weight)]
    return [*args, "--contrast-loss", loss], wait


def count(batch, n):
    if n not in (2, 3) or len(batch) != 24:
        raise ValueError("unexpected answer plan")
    return sum(
        a != b
        for q, r in zip(batch[::2], batch[1::2], strict=True)
        for a, b in zip(q.answer[:n], r.answer[:n], strict=True)
    )


def check_mass(run, batches, arm):
    _, n, weight = ARMS[arm]
    if n == 2:
        c.check_mass(run, batches, "outer")
        return
    start = targets = pairs = 0
    for row in run["curve"]:
        end = int(row["update"])
        span = batches[start:end]
        goals = sum(len(q.answer) for q in chain.from_iterable(span))
        contrasts = sum(count(b, n) for b in span)
        pairs += contrasts
        targets += goals
        if (
            not span
            or int(row["targets"]) != targets
            or int(row["interval_mass"]) != goals + weight * contrasts
        ):
            raise ValueError("different comparison mass")
        start = end
    if start != len(batches) or pairs != 52800:
        raise ValueError("did not compare all letter positions")


def reproduced(run, ref):
    if any(run[k] != ref[k] for k in ("seed", "final", "train", "plan")) or any(
        o["sha256"] != r["sha256"] or o["outputs"] != r["outputs"]
        for o, r in zip(run["observations"], ref["observations"], strict=True)
    ):
        raise ValueError("assignment baseline changed")


def report(data):
    base = c.r.read(m.BASE)
    c.verify(base)
    results = c.verify(data, arms=ARMS, setup=settings, audit=check_mass)
    for x, y in zip(
        (u for u in data["runs"] if u["arm"] == "joint"),
        (u for u in base["runs"] if u["arm"] == "outer"),
        strict=True,
    ):
        reproduced(x, y)
    c.describe(results)
    for suffix in ("", "-full"):
        print(
            "separate vs joint" + suffix,
            *c.effect(results["separate" + suffix][-1], results["joint" + suffix][-1]),
        )
    c.w.costs(data["runs"])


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
        out = c.train(
            args.train, args.binary, args.jobs, arms=ARMS, setup=settings, audit=check_mass
        )
        c.r.write(args.archive, out)
    report(c.r.read(args.archive))
