"""Vary existing cell gates and stimulus duration while learning to distinguish order."""

import argparse
from pathlib import Path

import dialog_word_syllables as m

r = m.r
# recurrent, input, bias, number of neural ticks per symbol
ARMS = {
    "medium": (-2, 8, -0.5, 1),
    "short": (-1, 8, -0.5, 1),
    "default": (-4, 8, -0.5, 1),
    "weak": (-4, 4, -0.5, 1),
    "language": (-1, 4, -0.5, 1),
    "two": (-4, 8, -0.5, 2),
    "three": (-4, 8, -0.5, 3),
    "long": (-6, 8, -0.5, 1),
}


def prepare(seed, arm):
    seq, opts, code, indices = m.prepare(seed, "mix")
    rec, inp, bias, ticks = ARMS[arm]
    i = opts.index("--cell-gate") + 1
    opts[i : i + 3] = map(str, (rec, inp, bias))
    opts[5] = str(ticks)
    j = opts.index("--response-wait")
    if ticks == 3:
        del opts[j : j + 2]
    else:
        opts[j + 1] = str(3 - ticks)
    return seq, opts, code, indices


def train(root, binary, jobs, arms=ARMS, seeds=m.z.SEEDS):
    return m.train(root, binary, jobs, tuple(arms), seeds, design=prepare)


def verify(data):
    return m.n.verify_design(data, prepare, m.words, set(), full=True)


def describe(data):
    m.describe(data, audit=verify)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=4)
    args = cli.parse_args()
    if args.train:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        d = train(args.train, args.binary, args.jobs)
        r.write(args.archive, d)
    describe(r.read(args.archive))
