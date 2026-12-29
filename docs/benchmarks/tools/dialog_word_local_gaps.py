"""Vary the timing locally while keeping the same balanced syllable contrasts."""

import argparse
from itertools import product
from pathlib import Path

import dialog_word_jitter as j

m, r = j.m, j.r
PATTERNS = ("3", "4", "5", "35", "345", "135", "12", "012", "035", "0345")
ARMS = {
    f"g{q}-{label}": (",".join(q), start)
    for (label, start), q in product((("late", m.HALF + 1), ("all", 1)), PATTERNS)
}


def prepare(seed, arm):
    positions, start = ARMS[arm]
    seq, opts, code, indices = j.tail.prepare(seed, "finish")
    return seq, opts + ["--input-pauses", "choose", positions, str(start)], code, indices


def train(root, binary, jobs, arms=ARMS, seeds=m.z.SEEDS):
    return m.train(root, binary, jobs, tuple(arms), seeds, design=prepare)


def verify(data):
    if set(data["arms"]) != set(ARMS):
        raise ValueError("incomplete timing comparison")
    by = m.n.verify_design(data, prepare, m.words, set(), full=True)
    for seed in data["seeds"]:
        seq, _, code, _ = j.tail.prepare(seed, "finish")
        validate(seq, code)
        rows = [run for run in data["runs"] if run["seed"] == seed]
        if len({(run["train"], run["plan"], run["lexicon"]) for run in rows}) != 1:
            raise ValueError("changed examples or batches")
    return by


def validate(seq, code):
    for prompt in {q.prompt for batch in seq for q in batch}:
        ids = code.encode(prompt)
        if len(ids) <= 5:
            raise ValueError("missing unambiguous gap")
        if prompt.startswith("Ein "):
            name = prompt.split()[1]
            if [ids[:k] for k in (3, 4, 5)] != [code.encode("Ein " + name[:i]) for i in (2, 4, 6)]:
                raise ValueError("invalid subword position")
        elif not prompt.startswith("Wie "):
            raise ValueError("unexpected question")
    if len(seq) != m.HALF * 2 or any(m.HALF % len(q) for q in PATTERNS):
        raise ValueError("incomplete balanced blocks")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=5)
    cli.add_argument("--prior", type=Path)
    args = cli.parse_args()
    if args.train:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(args.archive, train(args.train, args.binary, args.jobs))
    data = r.read(args.archive)
    if args.prior:
        j.compare(data, r.read(args.prior), starts={k: v[1] for k, v in ARMS.items()})
    m.describe(data, audit=verify)
