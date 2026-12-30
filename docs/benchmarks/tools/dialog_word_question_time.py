"""Same cue and question content. Vary only the placement of unforced ticks."""

import argparse
from pathlib import Path

import dialog_word_local_gaps as g

m, j, r = g.m, g.j, g.r
# The last event is '?'. Counting backwards, -3/-2/-1 are before,
# between or after the last two queried syllables at ANY prompt length.
SITES = {
    "end": (0, -3, -1),
    "inside": (0, -3, -2),
    "stop": (0, -1, -2),
    "word": (0, -4, -1),
    "before": (0, 3, -3),
    "after": (0, 5, -1),
    "initial": (0, 1, -3),
    "last": (0, 1, -1),
    "initial-end": (0, 0, 1, 2, -3, -1),
    "both-end": (0, 0, 3, 5, -3, -1),
    "both": (0, 0, 0, 3, 4, 5, -3, -2, -1),
    "all": (0, 0, 0, 3, 4, 5, -3, -2, -1),
}
ARMS = {
    k: (",".join(map(str, values)), 1 if k == "all" else m.HALF + 1) for k, values in SITES.items()
}


def prepare(seed, arm):
    positions, start = ARMS[arm]
    seq, opts, code, indices = j.tail.prepare(seed, "finish")
    return seq, opts + ["--input-pauses", "choose", positions, str(start)], code, indices


def train(root, binary, jobs, arms=ARMS, seeds=m.z.SEEDS):
    return m.train(root, binary, jobs, tuple(arms), seeds, design=prepare)


def validate(seq, code):
    g.validate(seq, code)
    for q in {q.prompt for batch in seq for q in batch}:
        ids = code.encode(q)
        suffix = q.split()[-1]
        if len(ids) <= 5 or len(suffix) != 7:
            raise ValueError("unexpected question")
        for i in range(1, 5):
            if ids[-i:] != code.encode(suffix[8 - 2 * i :]):
                raise ValueError("unexpected end-relative token index")
    for pos in SITES.values():
        if m.HALF % len(pos) or 3 * pos.count(0) != len(pos):
            raise ValueError("unbalanced time budget")


def verify(data):
    if tuple(data["arms"]) != tuple(ARMS) or tuple(data["seeds"]) != tuple(m.z.SEEDS):
        raise ValueError("incomplete question-time design")
    by = m.n.verify_design(data, prepare, m.words, set(), full=True)
    for seed in data["seeds"]:
        seq, _, code, _ = j.tail.prepare(seed, "finish")
        validate(seq, code)
        rows = [run for run in data["runs"] if run["seed"] == seed]
        if len({(run["train"], run["plan"], run["lexicon"]) for run in rows}) != 1:
            raise ValueError("changed examples or batches")
    return by


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=3)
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
