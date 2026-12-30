"""Cross temporal co-occurrence with instructions held out in two independent splits."""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path

import dialog_word_rule_overlap as z

l, x, r, w = z.l, z.x, z.r, z.w
SEEDS = l.SEEDS
GAPS = ("direct", "omit")
PLANS = ("linked-repeat", "linked-same", "linked-switch", "single-repeat", "single-same")
ARMS = {
    f"{gap}-{plan}": (timing, gap, kind)
    for gap, plan in product(GAPS, PLANS)
    for timing, kind in [plan.split("-")]
}
BEGIN = 16
SPAN = 1024
END = BEGIN + SPAN
UPDATES = l.s.UPDATES
NORMAL = (0, 1, 2, 3)
PAIRS = (0, 2, 1, 3)


def partners(source, seed, index):
    """Match questions without reusing either content word across the boundary."""
    choices = {
        a: w.arrange([b for b in source if set(a).isdisjoint(b)], seed, f"next/{index}/{a}")
        for a in source
    }
    assigned = {}

    def place(a, used):
        for b in choices[a]:
            if b not in used:
                used.add(b)
                if b not in assigned or place(assigned[b], used):
                    assigned[b] = a
                    return True
        return False

    if not all(place(a, set()) for a in source):
        raise ValueError("could not separate contents")
    return {a: b for b, a in assigned.items()}


def duration(step):
    return 2 if BEGIN <= step < END else 1


def settings(seed, spec):
    timing, _gap, _kind = spec
    if spec not in ARMS.values():
        raise ValueError(spec)
    args = z.settings(seed, ("paired", "bridge"))
    if timing == "linked":
        return args + ["--turns", ",".join(str(duration(i)) for i in range(UPDATES))]
    return args + [
        "--contrast-order",
        f"{BEGIN}@0,1,2,3/{SPAN}@0,2,1,3/{UPDATES - END}@0,1,2,3",
    ]


def group(a, b, v, varied, kind):
    for i in range(4):
        rank = i if varied else i % 2
        if varied and kind == "same":
            second = rank ^ 2
        elif varied and kind == "switch":
            second = rank ^ 3
        else:
            second = rank
        yield l.item(a, v, (v + rank) % 4)
        yield l.item(b, v, (v + second) % 4)


def batches(seed, gap, kind):
    if gap not in GAPS or kind not in ("repeat", "same", "switch"):
        raise ValueError((gap, kind))
    split = GAPS.index(gap)
    # The first 384 rows independently determine the vocabulary in every cell.
    result = l.batches(seed, "cycle", BEGIN)
    source = l.contents(seed)["train"] + [(word, word) for word in l.WORDS]
    for index in range(SPAN // 32):
        pairs = partners(source, seed, index)
        blocks = w.arrange(list(product(source, range(4))), seed, f"stream/{index}")
        for j in range(0, len(blocks), 3):
            result.append(
                tuple(
                    q
                    for a, v in blocks[j : j + 3]
                    for q in group(a, pairs[a], v, v % 2 != split, kind)
                )
            )

    def practice(_, plan, index):
        return l.instructions(split, plan, index)

    result.extend(l.batches(seed, "bridge", UPDATES - END, choose=practice))
    return result


def reorganize(j, batch):
    order = PAIRS if duration(j) == 2 else NORMAL
    return tuple(batch[base + i] for base in range(0, len(batch), 4) for i in order)


def compare_batches(base, changed, kind):
    """Match exact training records, comparison pairs and ordinary response labels."""
    n = 0
    for j, (a, b) in enumerate(zip(base, changed, strict=True)):
        if len(a) != 24 or len(b) != 24 or (duration(j) == 1 and a != b):
            raise ValueError("wrong group width or unmatched endpoint")
        if a == b:
            continue
        if a[::2] != b[::2] or (kind == "same" and [q.answer for q in a] != [q.answer for q in b]):
            raise ValueError("first request or answer order changed")
        u, v = reorganize(j, a), reorganize(j, b)
        if Counter(frozenset(u[i : i + 2]) for i in range(0, 24, 2)) != Counter(
            frozenset(v[i : i + 2]) for i in range(0, 24, 2)
        ):
            raise ValueError("different comparison partners")
        n += sum(p != q for p, q in zip(a, b, strict=True))
    if n != (0 if kind == "repeat" else SPAN * 6):
        raise ValueError("wrong number of changed second instructions")


def train(root, binary, jobs, resume=False):
    return x.train_cached(
        root,
        binary,
        jobs,
        ARMS,
        SEEDS,
        settings,
        batches,
        resume,
        encode=l.vocabulary,
        execute=l.one,
    )


def verify(data):
    out = {}
    prev = None
    for (seed, name), record in zip(product(SEEDS, ARMS), data["runs"], strict=True):
        if (seed, name) != (record["seed"], record["arm"]):
            raise ValueError("wrong assignment")
        spec = ARMS[name]
        timing, gap, kind = spec
        if prev != (seed, gap):
            if prev is None or seed != prev[0]:
                vocab = None
            prev = seed, gap
            base = batches(seed, gap, "repeat")
            split = GAPS.index(gap)
            panel = l.panel(seed)
            seen = {q.prompt for batch in base for q in batch}
            for label, _, _, v, k, q in l.contexts(seed):
                if (q.prompt in seen) != (label == "train" and l.group(split, v, k) != "test"):
                    raise ValueError("unexpected held instruction or content")
        seq = base if kind == "repeat" else batches(seed, gap, kind)
        compare_batches(base, seq, kind)
        code, lexicon = l.vocabulary(seq)
        if vocab is not None and vocab != code.vocab:
            raise ValueError("inconsistent vocabulary")
        vocab = code.vocab
        code.audit(record, seq, l.EPOCHS, settings(seed, spec), lexicon)
        ordered = [reorganize(j, batch) for j, batch in enumerate(seq)]
        z.weight(record["curve"], ordered, "paired")
        if (
            sum(
                a.answer != b.answer
                for row in ordered
                for a, b in zip(row[::2], row[1::2], strict=True)
            )
            != 19440
        ):
            raise ValueError("wrong active contrast mass")
        for epoch, obs in enumerate(record["observations"], 1):
            decoded = l.lex.decode(obs, code, panel, data["engine"], x.WAIT)
            out[seed, gap, f"{timing}-{kind}", epoch] = z.score(
                seed,
                "bridge",
                decoded,
                instruction_seed=split,
            )
    return out


def evaluate(by):
    def total(seed, name, key=("novel", "all")):
        return sum(by[seed, gap, name, l.EPOCHS][key] for gap in GAPS)

    def gain(seed, timing):
        return total(seed, timing + "-same") - total(seed, timing + "-repeat")

    exact = sum(total(s, "linked-same") for s in SEEDS)
    practiced = sum(total(s, "linked-same", ("novel", "seen", "full")) for s in SEEDS)
    extra = sum(gain(s, "linked") for s in SEEDS)
    wins = sum(gain(s, "linked") > 0 for s in SEEDS)
    interaction = extra - sum(gain(s, "single") for s in SEEDS)
    other = exact - sum(total(s, "linked-switch") for s in SEEDS)
    return (
        exact,
        practiced,
        extra,
        wins,
        interaction,
        other,
        (
            exact >= 64
            and practiced >= 80
            and extra >= 20
            and wins >= 3
            and interaction >= 16
            and other >= 12
        ),
    )


def describe(data):
    out = verify(data)
    print("order epoch | practiced/96 held/96 all/96 | held correct/384 | direct+omit by start")
    for plan, i in product(PLANS, range(1, l.EPOCHS + 1)):
        cells = [out[s, g, plan, i] for s, g in product(SEEDS, GAPS)]
        c = sum(cells, Counter())
        print(
            plan,
            i,
            *(c["novel", g, "full"] for g in ("seen", "held")),
            c["novel", "all"],
            c["novel", "held", "correct"],
            *(v["novel", "all"] for v in cells),
        )
    print("decision", *evaluate(out))
    w.costs(data["runs"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--resume-grid", action="store_true")
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", default=3, type=int)
    args = cli.parse_args()
    if args.resume_grid and not args.train:
        cli.error("--resume-grid requires --train")
    if args.train:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(args.archive, train(args.train, args.binary, args.jobs, args.resume_grid))
    describe(r.read(args.archive))
