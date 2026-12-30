"""Train the same comparisons with equal numbers of silent ticks in different positions."""

import argparse
from itertools import product
from pathlib import Path

import dialog_word_suffix as tail

m, r = tail.m, tail.r
ARMS = {
    f"{kind}-{n}-{label}": (kind, n, j)
    for (j, label), n, kind in product(
        ((m.HALF + 1, "late"), (1, "all")), (1, 4, 8), ("random", "even")
    )
}


def prepare(seed, arm):
    seq, opts, code, indices = tail.prepare(seed, "finish")
    return seq, opts + ["--input-pauses", *map(str, ARMS[arm])], code, indices


def train(root, binary, jobs, arms=ARMS, seeds=m.z.SEEDS):
    return m.train(root, binary, jobs, tuple(arms), seeds, design=prepare)


def verify(data):
    if set(data["arms"]) != set(ARMS):
        raise ValueError("incomplete timing comparison")
    v = m.n.verify_design(data, prepare, m.words, set(), full=True)
    for s in data["seeds"]:
        records = [r for r in data["runs"] if r["seed"] == s]
        if len({(r["train"], r["plan"], r["lexicon"]) for r in records}) != 1:
            raise ValueError("training order changed")
        _, _, code, _ = tail.prepare(s, "finish")
        # No prompt can saturate the pause budget.
        if len(code.encode(m.z.ask("value", m.words(s)[0][0]))) <= max(a[1] for a in ARMS.values()):
            raise ValueError("pause budget not realized")
    return v


def compare(data, source, *, starts=None, extra=4):
    if starts is None:
        starts = {k: v[2] for k, v in ARMS.items()}
    known = {q["seed"]: q for q in source["runs"] if q["arm"] == "finish"}
    for record in data["runs"]:
        ref = known[record["seed"]]
        for k in ("vocab", "counts", "train", "plan", "lexicon"):
            if ref[k] != record[k]:
                raise ValueError(f"{k} changed")
        if ref["settings"] != record["settings"][:-extra]:
            raise ValueError("unexpected control condition")
        if starts[record["arm"]] > 1:
            for a, b in zip(record["observations"][:2], ref["observations"][:2], strict=True):
                if any(a[f] != b[f] for f in ("sha256", "questions", "ids")):
                    raise ValueError("acquisition changed before first intervention")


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
        d = train(args.train, args.binary, args.jobs)
        r.write(args.archive, d)
    study = r.read(args.archive)
    if args.prior:
        compare(study, r.read(args.prior))
    m.describe(study, audit=verify)
