"""Cross the existing second cell state with core feedback at fixed contact budget."""

import argparse
import math
from itertools import product
from pathlib import Path
from statistics import median

import dialog_word_serial_contrast as c

BASE = Path(__file__).resolve().parents[1] / "dialog-words" / "serial-contrast.json.gz"
SLOW = {"none": None, "negative": -0.75, "positive": 0.75}
ARMS = {f"{s}-{k}": (s, k) for k, s in product((0, 4), SLOW) if k or SLOW[s] is not None}
FIELDS = ("slow_retention", "slow_input", "slow_coupling")


def settings(seed, arm):
    args, wait = c.settings(seed, "outer")
    s, k = ARMS[arm]
    if SLOW[s] is not None:
        args += ["--slow-state", "0.95", "0.05", str(SLOW[s])]
    if k:
        args += ["--input-feedback", str(k)]
    return args, wait


def parameters(arm, curve):
    slow = SLOW[ARMS[arm][0]] is not None
    values = []
    for row in curve:
        if (int(row["neurons"]), int(row["edges"])) != (46, 713):
            raise ValueError("unexpected growth")
        if any((k in row) != slow for k in FIELDS):
            raise ValueError("wrong slow-state configuration")
        if slow:
            v = tuple(float(row[k]) for k in FIELDS)
            if not all(map(math.isfinite, v)) or not 0 <= v[0] <= 1:
                raise ValueError("invalid slow state")
            values.append(v)
    return values


def check_mass(run, batches, _arm):
    c.check_mass(run, batches, "outer")


def report(data):
    base = c.r.read(BASE)
    if base["engine"] != data["engine"]:
        raise ValueError("different engine")
    ref = c.verify(base)["outer"]
    out = c.verify(data, arms=ARMS, setup=settings, audit=check_mass)
    estimates = {"none-0": ref, **out}
    c.describe(estimates)
    for k in ARMS:
        graphs = [run for run in data["runs"] if run["arm"] == k]
        values = [parameters(k, run["curve"]) for run in graphs]
        if values[0]:
            print(
                "terminal",
                k,
                *[
                    (round(min(x), 4), round(median(x), 4), round(max(x), 4))
                    for x in zip(*(v[-1] for v in values), strict=True)
                ],
            )
        print("vs none-0", k, *c.effect(out[k][-1], ref[-1]))
    for label in SLOW:
        print(
            "feedback", label, *c.effect(estimates[label + "-4"][-1], estimates[label + "-0"][-1])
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
            cli.error("specify --binary and a new archive")
        out = c.train(
            args.train, args.binary, args.jobs, arms=ARMS, setup=settings, audit=check_mass
        )
        c.r.write(args.archive, out)
    report(c.r.read(args.archive))
