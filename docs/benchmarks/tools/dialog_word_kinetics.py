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


def compare(data, prior):
    controls = {r["seed"]: r for r in prior["runs"] if r["arm"] == "mix"}
    current = {r["seed"]: r for r in data["runs"] if r["arm"] == "default"}
    if set(current) != set(data["seeds"]) or current.keys() != controls.keys():
        raise ValueError("unmatched control graphs")
    for seed, row in current.items():
        ref = controls[seed]
        for k in ("vocab", "counts", "lexicon", "settings", "train", "plan", "final"):
            if row[k] != ref[k]:
                raise ValueError(f"{seed} control changed: {k}")
        for a, b in zip(row["curve"], ref["curve"], strict=True):
            if a | {"seconds": 0} != b | {"seconds": 0}:
                raise ValueError(f"{seed} learning curve changed")
        for a, b in zip(row["observations"], ref["observations"], strict=True):
            for key in ("sha256", "questions", "ids"):
                if a[key] != b[key]:
                    raise ValueError(f"{seed} replay changed: {key}")


def describe(data):
    rows = verify(data)
    m.describe(data, audit=lambda _: rows)
    print("disagreement with initial syllable + unordered suffix rule by seed")
    for k in data["arms"]:
        print(k, *(rows[s, k][-1][1]["suffix_error"] for s in data["seeds"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=4)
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
    describe(study)
