"""Vary pauses among the examples within a gradient step at unchanged total exposure."""

import argparse
from pathlib import Path

import dialog_word_question_time as q

m, r = q.m, q.r
LOCAL = ("g012-late", "g345-late", "g035-late", "g0345-late")
QUESTIONS = ("inside", "stop", "after", "both-end", "both", "all")
ARMS = {**{k: q.g.ARMS[k] for k in LOCAL}, **{k: q.ARMS[k] for k in QUESTIONS}}


def prepare(seed, arm):
    positions, start = ARMS[arm]
    seq, opts, code, indices = q.j.tail.prepare(seed, "finish")
    return seq, opts + ["--input-pauses", "within", positions, str(start)], code, indices


def train(root, binary, jobs, arms=ARMS, seeds=m.z.SEEDS):
    return m.train(root, binary, jobs, tuple(arms), seeds, design=prepare)


def compare(data, local, questions):
    reference = {(v["seed"], v["arm"]): v for study in (local, questions) for v in study["runs"]}
    for run in data["runs"]:
        other = reference[run["seed"], run["arm"]]
        for field in ("vocab", "counts", "train", "plan", "lexicon"):
            if run[field] != other[field]:
                raise ValueError(f"{field} changed")
        if run["settings"] != ["within" if key == "choose" else key for key in other["settings"]]:
            raise ValueError("unmatched learning settings")
        if ARMS[run["arm"]][1] > 1:
            for a, b in zip(run["observations"][:2], other["observations"][:2], strict=True):
                if any(a[k] != b[k] for k in ("sha256", "questions", "ids")):
                    raise ValueError("early experience changed")


def verify(data):
    if tuple(data["arms"]) != tuple(ARMS) or tuple(data["seeds"]) != tuple(m.z.SEEDS):
        raise ValueError("incomplete within-batch comparison")
    by = m.n.verify_design(data, prepare, m.words, set(), full=True)
    for seed in data["seeds"]:
        seq, _, code, _ = q.j.tail.prepare(seed, "finish")
        q.validate(seq, code)
        if any(len(batch) != 24 for batch in seq):
            raise ValueError("variable batch size")
    for arm, (sites, start) in ARMS.items():
        positions = list(map(int, sites.split(",")))
        blocks, remaining = divmod(m.HALF * 2 + 1 - start, len(positions))
        if remaining:
            raise ValueError("incomplete time block")
        print("extra-ticks", arm, 24 * blocks * (len(positions) - positions.count(0)))
    return by


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=3)
    args = cli.parse_args()
    if args.train:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a new archive")
        r.write(args.archive, train(args.train, args.binary, args.jobs))
    data = r.read(args.archive)
    compare(
        data,
        *(
            r.read(args.archive.with_name(name + ".json.gz"))
            for name in ("local-gaps", "question-time")
        ),
    )
    m.describe(data, audit=verify)
