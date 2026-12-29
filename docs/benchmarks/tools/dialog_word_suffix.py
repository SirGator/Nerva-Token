"""Can a graph learn to discriminate syllables when a swap is the only cue?"""

import argparse
from itertools import chain
from pathlib import Path

import dialog_word_syllables as m

r = m.r
ARMS = ("only", "frequent", "start", "finish", "mix", "shuffle", "fast", "two")


def replace_pairs(batch, all_pairs):
    out = []
    for j in range(0, len(batch), 6):
        group = batch[j : j + 6]
        a, c = (q.prompt.split(" ")[1] for q in group[:2])
        if not all_pairs and m.relation(a, c) != "order":
            out.extend(group)
            continue
        b = a[:2] + a[4:] + a[2:4]
        for i, animal in enumerate(m.z.CATEGORY):
            # Keep the location of all bare questions and the answer imbalance
            # within every contrast. The reassignment is a bijection on names.
            negative = group[3 * i + 2]
            assert negative.answer == m.z.UNKNOWN and negative.prompt.endswith(c + "?")
            q = (
                m.w.Case(m.z.ask("value", b), m.z.UNKNOWN)
                if negative.prompt.startswith("Wie")
                else m.h.hint(a, b, animal)
            )
            out.extend((group[3 * i], m.h.hint(b, b, animal), q))
    return tuple(out)


def prepare(seed, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    seq, opts, code, _ = m.prepare(seed, "order")
    if arm in ("only", "fast", "two", "frequent"):
        seq = [replace_pairs(g, arm != "frequent") for g in seq]
    else:
        a = [replace_pairs(g, True) for g in seq[: m.HALF]]
        b = m.half(seed, "changes", 1)
        if arm == "mix":
            seq = list(chain.from_iterable(zip(a, b, strict=True)))
        elif arm == "shuffle":
            seq = m.w.arrange(a + b, seed, "suffix/shuffle")
        elif arm == "start":
            seq = a + b
        else:
            seq = b + a
    if arm == "fast":
        opts[opts.index("--cell-gate") + 1] = "-1"
    if arm == "two":
        opts[5] = "2"
        opts[opts.index("--response-wait") + 1] = "1"
    train, _ = m.words(seed)
    forms = {m.h.hint(k, k, i) for k in train for i in m.z.CATEGORY}
    return seq, opts, code, m.t.selection(seq, forms)


def train(root, binary, jobs, arms=ARMS, seeds=m.z.SEEDS):
    return m.train(root, binary, jobs, arms, seeds, design=prepare)


def verify(data):
    return m.n.verify_design(data, prepare, m.words, {"only", "fast", "two", "frequent"}, full=True)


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
