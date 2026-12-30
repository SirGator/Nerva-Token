"""Show both questions and both possible definitions side by side during learning."""

import argparse
from itertools import chain, product
from pathlib import Path

import dialog_word_suffix as tail

m, r = tail.m, tail.r
ARMS = ("late", "shuffle", "mixed", "early", "spaced", "stagger", "gaps", "plastic", "static")
PASSES = 159


def comparisons(seed):
    train, _ = m.words(seed)
    groups = []
    for a in train:
        b = a[:2] + a[4:] + a[2:4]
        if b not in train or a == b:
            raise ValueError("unbalanced name panel")
        if a < b:
            groups.append(
                tuple(
                    m.h.hint(i, j, animal)
                    for animal in m.z.CATEGORY
                    for j, i in product((a, b), repeat=2)
                )
            )
    if len(groups) != 36:
        raise ValueError("unexpected number of pairs")
    return groups


def scheduled(seed):
    groups = comparisons(seed)
    # Each complete pass visits all 36 unordered pairs on both animals,
    # asking each of the two questions once per definition.
    for k in range(PASSES):
        ordered = m.w.arrange(groups, seed, f"decision/complete/{k}")
        for i in range(0, len(ordered), 3):
            yield tuple(chain.from_iterable(ordered[i : i + 3]))


def order(a, b, arm, seed):
    if len(a) != len(b) or len(a) != m.HALF:
        raise ValueError("uneven lessons")
    if arm == "shuffle":
        return m.w.arrange(a + b, seed, "decision/mixture")
    if arm == "mixed":
        return list(chain.from_iterable(zip(a, b, strict=True)))
    if arm == "early":
        return b + a
    if arm == "spaced":
        # Complete 12-update chunks. Distribute two thirds of the second
        # material instead of changing any question or feedback.
        cut = m.HALF // 3
        return (
            a[:cut]
            + [x for h in range(0, 2 * cut, 12) for x in b[h : h + 12] + a[cut + h : cut + h + 12]]
            + b[2 * cut :]
        )
    if arm == "stagger":
        # One third mixed review at the end, last batch is still B.
        cut = m.HALF // 3
        return (
            a[: 2 * cut]
            + b[: 2 * cut]
            + list(chain.from_iterable(zip(a[2 * cut :], b[2 * cut :], strict=True)))
        )
    return a + b


def prepare(seed, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    train, _ = m.words(seed)
    a = m.half(seed, "changes", 1)
    b = list(scheduled(seed))
    seq = order(a, b, arm, seed)
    forms = {m.h.hint(k, k, i) for k in train for i in m.z.CATEGORY}
    code = m.t.Code(m.z.ALPHABET, m.n.MERGES, forms)
    args = m.w.recipe(
        seed,
        m.z.EPOCHS,
        core=32,
        degree=24,
        ticks=1,
        plastic=arm == "plastic",
        writes=0 if arm == "static" else 0.65,
        alphabet=m.z.ALPHABET,
    )
    args[2] = str(m.n.MERGES)
    args += ["--response-wait", "2", "--lexicon", "vocab.txt"]
    if arm == "gaps":
        args += ["--input-pauses", "choose", "0,0,0,3,4,5,-3,-2,-1", str(m.HALF + 1)]
    return seq, args, code, m.t.selection(seq, forms)


def train(root, binary, jobs, arms=ARMS, seeds=m.z.SEEDS):
    return m.train(root, binary, jobs, arms, seeds, design=prepare)


def verify(data):
    if tuple(data["arms"]) != ARMS or tuple(data["seeds"]) != tuple(m.z.SEEDS):
        raise ValueError("incomplete study")
    return m.n.verify_design(data, prepare, m.words, set(), full=True)


def control(data, prior):
    controls = {x["seed"]: x for x in prior["runs"] if x["arm"] == "finish"}
    for x in data["runs"]:
        other = controls[x["seed"]]
        if x["arm"] in {"late", "gaps"}:
            for a, b in zip(x["observations"][:2], other["observations"][:2], strict=True):
                if any(a[k] != b[k] for k in ("sha256", "questions", "ids")):
                    raise ValueError("first two epochs changed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--prior", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=3)
    args = cli.parse_args()
    if args.train:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a new archive")
        r.write(args.archive, train(args.train, args.binary, args.jobs))
    data = r.read(args.archive)
    if args.prior:
        control(data, r.read(args.prior))
    m.describe(data, audit=verify)
