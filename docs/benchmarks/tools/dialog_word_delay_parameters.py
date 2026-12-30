"""Vary existing receptor parameters and cell dynamics at fixed stimulus schedules."""

import argparse
from itertools import product
from pathlib import Path

import dialog_word_delay_training as t

w, r = t.w, t.r
PLANS = ("plain", "outer", "within", "spread")
SLOW = ["--slow-state", "0.95", "0.05"]
# Shared parameters only affect the input ports. Gate and slow state affect every cell.
SETUPS = {
    "learn": (None, "-4", "8", []),
    "memory": ("memory", "-4", "8", []),
    "bias": ("bias", "-4", "8", []),
    "both": ("both", "-4", "8", []),
    "mild": (None, "-1", "8", []),
    "more": (None, "-6", "8", []),
    "language": (None, "-1", "4", []),
    "negative": (None, "-4", "8", SLOW + ["-0.75"]),
    "positive": (None, "-4", "8", SLOW + ["0.75"]),
    "after": ("both", "-4", "8", SLOW + ["-0.75"]),
    "trace": ("both", "-4", "8", SLOW + ["0.75"]),
    "sustain": ("bias", "-6", "8", []),
}
ARMS = {f"{s}-{k}": t.ARMS[s] for s, k in product(PLANS, SETUPS)}


def plan(seed, arm):
    name, variant = arm.split("-")
    groups, seq, opts = t.plan(seed, name)
    shared, rec, gain, extra = SETUPS[variant]
    i = opts.index("--cell-gate") + 1
    opts[i : i + 2] = [rec, gain]
    if shared:
        opts += ["--shared-input", shared]
    return groups, seq, opts + extra


def train(root, binary, jobs):
    return t.train(root, binary, jobs, arms=ARMS, design=plan)


def analyze(data, prior):
    controls = {(run["seed"], run["arm"]): run for run in prior["runs"]}
    for run in data["runs"]:
        name, k = run["arm"].split("-")
        base = controls[run["seed"], name]
        for field in ("train", "plan"):
            if run[field] != base[field]:
                raise ValueError("unmatched exposure")
        if k == "learn" and (
            run["final"] != base["final"] or run["timed"]["records"] != base["timed"]["records"]
        ):
            raise ValueError("control does not reproduce prior data")
    return t.score(data, ARMS, design=plan)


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
    analyze(r.read(a.archive), r.read(a.archive.with_name("delay-training.json.gz")))
