"""Test recurrent core initialization and training time with irregularly interleaved commands."""

import argparse
from itertools import product
from pathlib import Path

import dialog_word_rule_spacing as x

u, w, r = x.u, x.w, x.r
s = u.s
REGIMES = {"base": (0.3, True), "mid": (0.65, True), "high": (0.95, True), "fixed": (0.3, False)}
FEEDBACK = ("growth", "back4", "back12")
ARMS = {
    f"{kind}-{init}-x{n}": ((kind, init), n)
    for n, init, kind in product((1, 2), REGIMES, FEEDBACK)
    if n == 2 or init != "base"
}


def batches(seed, cycles):
    if cycles not in (1, 2):
        raise ValueError("use one or two cycles")
    seq = x.batches(seed, "shuffle")
    if cycles == 2:
        seq += w.arrange(seq, seed, "second-spacing")
    return seq


def settings(seed, spec):
    (kind, init), _ = spec
    m, development = REGIMES[init]
    args = x.settings(seed, (kind, "shuffle"))
    args[8] = "plastic" if development else "fixed"
    args[args.index("--initial-memory") + 1] = str(m)
    return args


def train(root, binary, jobs, arms=ARMS, seeds=u.SEEDS):
    return u.train(root, binary, jobs, arms=arms, seeds=seeds, design=settings, series=batches)


def describe(source, arms=ARMS, seeds=u.SEEDS):
    return u.describe(source, arms, seeds, design=settings, series=batches)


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
