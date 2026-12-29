"""Which local comparisons preserve individual syllables while order is learned?"""

import argparse
from collections import Counter
from itertools import chain
from pathlib import Path

import dialog_word_suffix as tail

m = tail.m
r = m.r
# Number of comparisons per reference name in half B. Column 0
# transposes the suffix, 1..3 substitute a single syllable there.
CONTRASTS = {
    "last": (53, 0, 0, 53),
    "middle": (53, 0, 53, 0),
    "first": (53, 53, 0, 0),
    "both": (53, 0, 26, 27),
    "all": (53, 17, 18, 18),
    "mostly": (82, 8, 8, 8),
    "rare": (28, 26, 26, 26),
    "sparse": (100, 2, 2, 2),
}
ARMS = tuple(CONTRASTS)


def partners(seed, arm):
    sizes = CONTRASTS[arm]
    assert sum(sizes) == 106
    train, _ = m.words(seed)
    table = {}
    for a in train:
        seq = [a[:2] + a[4:] + a[2:4]] * sizes[0]
        for j, n in enumerate(sizes[1:]):
            same = sorted([a] + [c for c in train if m.x.distance(a, c) == (j,)])
            i = same.index(a)
            # At any fixed repetition this is a rotation on the set of
            # admissible alternatives, balancing their total appearance.
            seq.extend(same[(i + 1 + k % (len(same) - 1)) % len(same)] for k in range(n))
        table[a] = m.w.arrange(seq, seed, "positions/" + a)
    if Counter(chain.from_iterable(table.values())) != dict.fromkeys(train, 106):
        raise ValueError("unbalanced name exposure")
    return table


def prepare(seed, arm):
    seq, opts, code, indices = tail.prepare(seed, "finish")
    table = partners(seed, arm)
    pos = Counter()
    for batch in range(m.HALF, len(seq)):
        g = list(seq[batch])
        for offset in range(0, len(g), 6):
            a = g[offset].prompt.split(" ")[1]
            c = table[a][pos[a]]
            pos[a] += 1
            for i, animal in enumerate(m.z.CATEGORY):
                k = offset + 3 * i
                g[k + 1] = m.h.hint(c, c, animal)
                old = g[k + 2]
                g[k + 2] = (
                    m.w.Case(m.z.ask("value", c), m.z.UNKNOWN)
                    if old.prompt.startswith("Wie")
                    else m.h.hint(a, c, animal)
                )
        seq[batch] = tuple(g)
    if pos != dict.fromkeys(table, 106) or max(map(int, indices.splitlines())) >= m.HALF * 24:
        raise ValueError("changed reference curriculum")
    return seq, opts, code, indices


def train(root, binary, jobs, arms=ARMS, seeds=m.z.SEEDS):
    return m.train(root, binary, jobs, arms, seeds, design=prepare)


def verify(data):
    rows = m.n.verify_design(data, prepare, m.words, set(ARMS), full=True)
    by_seed = {}
    for run in data["runs"]:
        initial = [o["sha256"] for o in run["observations"][:2]]
        if by_seed.setdefault(run["seed"], initial) != initial:
            raise ValueError("initial learning diverged")
    return rows


def compare(data, source):
    initial = {q["seed"]: q for q in source["runs"] if q["arm"] == "finish"}
    for record in data["runs"]:
        first = initial[record["seed"]]
        for k in ("vocab", "counts", "settings", "lexicon"):
            if record[k] != first[k]:
                raise ValueError("reference mismatch")
        if len(record["observations"]) != 4:
            raise ValueError("missing stage")
        for a, b in zip(record["observations"][:2], first["observations"][:2], strict=True):
            for k in ("sha256", "questions", "ids"):
                if a[k] != b[k]:
                    raise ValueError("first two stages did not reproduce")


def describe(data):
    rows = verify(data)
    print("seed arm complete per stage / same other suffix_errors single1 single2 single3")
    for (s, k), stages in rows.items():
        a = stages[-1][1]
        print(
            s,
            k,
            *(t[1]["complete"] for t in stages),
            a["matched"],
            a["missing"],
            a["order_last_two_bad"],
            a["near1"],
            a["near2"],
            a["near3"],
        )
    m.w.costs(data["runs"])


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
