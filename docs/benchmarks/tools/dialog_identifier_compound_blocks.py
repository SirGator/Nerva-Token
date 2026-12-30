"""Control which part of a compound identifier changes inside each training pair."""

import argparse
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path

import dialog_identifier_compound as x

p, lex, base, r = x.p, x.lex, x.base, x.r
# For (a,b,c,d), use the Cartesian product (a,b) x (c,d) and both
# orientations. This is a decomposition of the 96 training edges into
# four-cycles. Their diagonals are also distinct training edges, so no
# group even contains both components of an unseen name.
CYCLES = (
    (0, 2, 4, 6),
    (0, 7, 2, 13),
    (0, 4, 7, 11),
    (2, 4, 9, 13),
    (1, 14, 4, 7),
    (1, 7, 5, 11),
    (3, 9, 5, 7),
    (3, 7, 10, 12),
    (0, 6, 3, 10),
    (0, 3, 9, 14),
    (0, 14, 5, 12),
    (2, 9, 11, 14),
    (1, 11, 8, 14),
    (2, 11, 5, 15),
    (6, 13, 9, 11),
    (6, 9, 12, 15),
    (2, 5, 8, 12),
    (8, 10, 12, 14),
    (1, 15, 3, 12),
    (3, 6, 8, 13),
    (1, 4, 6, 10),
    (5, 8, 10, 15),
    (1, 10, 13, 15),
    (4, 13, 8, 15),
)
# Same training texts. For the last six arms even batch membership agrees.
ARMS = {
    "scatter": ("shuffle", False),
    "packed": ("second", False),
    "second": ("second", True),
    "columns": ("first", False),
    "first": ("first", True),
    "alternate": ("alternate", False),
    "mixed": ("alternate", True),
}
BATCH = 32
UPDATES = x.B // BATCH


@lru_cache(maxsize=1)
def exercises():
    edges = [tuple(x.TOKENS.index(t) for t in pair) for pair in x.pairs(False)]
    seen = Counter()
    groups = []
    for t, cycle in enumerate(CYCLES):
        indices = [edges.index(tuple(sorted(pair))) for pair in product(cycle[:2], cycle[2:])]
        used = set()
        for j in range(14):
            op = (t + j) % 8
            allowed = set(range(1, 10)) - {x.operands(i, op)[2] for i in indices}
            digit = min(
                (d for d in allowed if (op, d) not in used),
                key=lambda d: (
                    seen[op, d],
                    sum(seen[k, d] for k in range(8)),
                    p.sha(f"{t}/{j}/{d}"),
                ),
            )
            seen[op, digit] += 1
            used.add((op, digit))
            groups.append((t, op, digit))
    if len(seen) != 72 or set(seen.values()) != {4, 5}:
        raise ValueError("unbalanced operand table")
    return tuple(sorted(groups, key=lambda group: p.sha(f"train/group/{group}")))


def axis_at(mode, epoch):
    if mode == "alternate":
        return ("second", "first")[epoch % 2]
    return mode


def group_rows(index, epoch, mode):
    t, op, digit = exercises()[index]
    a, b, c, d = (x.TOKENS[i] for i in CYCLES[t])
    kind = ("terminal", "late")[(epoch + index) % 2]
    for lhs, rhs in (((a, b), (c, d)), ((c, d), (a, b))):
        for i, j in product(lhs, rhs):
            parts = (j, i) if axis_at(mode, epoch) == "first" else (i, j)
            yield next(x.task(parts, op, digit, kind, f"block-{index}-{parts[0]}-{parts[1]}"))


def block_size(i):
    # 168 batches with eight compounds and 84 with sixteen per epoch.
    return 16 if i % 3 == 2 else 8


@lru_cache(maxsize=1)
def common():
    keep = set(map(int, lex.selection().splitlines()))
    rows = [q for i, q in enumerate(base.task.samples("pair")) if i in keep]
    if len(rows) != 5376:
        raise ValueError("changed common tasks")
    return tuple(sorted(rows, key=lambda q: p.sha(f"shared/{q.key}")))


def selection():
    return "".join(
        f"{i + k}\n"
        for i in range(0, 2 * x.B, BATCH)
        for k in range(block_size(i // BATCH), BATCH, 2)
    )


def samples(mode):
    # Two periods together use every common example twice. Adjacent
    # duplicates leave all three prefix labels identical in these pairs.
    it = iter(common())
    for epoch in range(2):
        data = [q for i in range(len(exercises())) for q in group_rows(i, epoch, mode)]
        if mode == "shuffle":
            data.sort(key=lambda q: p.sha(f"scatter/{q.key}"))
        offset = 0
        for j in range(UPDATES):
            size = block_size(j)
            yield from data[offset : offset + size]
            offset += size
            for _ in range((BATCH - size) // 2):
                q = next(it)
                yield q
                yield q
        if offset != len(data):
            raise ValueError("unconsumed compounds")
    if next(it, None) is not None:
        raise ValueError("unconsumed shared data")


def lessons():
    return [
        [
            (i, i + BATCH)
            for i in sorted(
                range((e % 2) * x.B, (e % 2 + 1) * x.B, BATCH),
                key=lambda i: p.sha(f"batch/{e}/{i}"),
            )
        ]
        for e in range(18)
    ]


def recipe(arm):
    _, contrast = ARMS[arm]
    return x.recipe("mix") + ["--ordered"] + (["--contrast-prefix", 3, 1, 1] if contrast else [])


@lru_cache(maxsize=4)
def corpus(mode):
    if mode not in {m for m, _ in ARMS.values()}:
        raise ValueError("unknown grouping")
    rows = list(samples(mode))
    panel = [*x.cases(), *base.prompts()]
    if (
        len(rows) != 2 * x.B
        or {q.prompt for q in rows} & {q.prompt for q in panel}
        or {q.answer for q in rows} & {q.answer for q in panel}
        or len({q.prompt: q.answer for q in rows}) != len({(q.prompt, q.answer) for q in rows})
    ):
        raise ValueError("unexpected overlap or duplicate instruction")
    return "".join(f"{q.prompt}\t{q.answer}\n" for q in rows)


def prepare(root, binary, arm):
    root.mkdir(exist_ok=False, parents=True)
    mode, _ = ARMS[arm]
    (root / "train.tsv").write_text(corpus(mode), encoding="utf-8")
    (root / "words.txt").write_text(selection(), encoding="ascii")
    (root / "stages").write_text(base.audit.lesson_text(lessons(), 2 * x.B), encoding="ascii")
    if tuple(9 * n for n in x.inventory(root, binary, "mix")) != x.budget("mix"):
        raise ValueError("changed training exposure")
    # Check the first three labels with the actual training tokenizer.
    rows = list(samples(mode))
    _, enc = lex.coverage.read(
        binary,
        root / "train.tsv",
        256,
        sorted({v for q in rows if q.group == "compound" for v in (q.name, q.answer)}),
        lexicon="words.txt",
    )
    if len(enc) != 192 + 2688 or any(
        enc[q.answer][:3] != enc[q.name] for q in rows if q.group == "compound"
    ):
        raise ValueError("compound output ports differ from input names")
    if mode != "shuffle":
        for i in range(0, len(rows), 2):
            a, b = rows[i : i + 2]
            if i % BATCH >= block_size(i // BATCH):
                if a != b:
                    raise ValueError("unexpected contrast on common tasks")
                continue
            axis = axis_at(mode, i // x.B)
            differences = [k for k in range(3) if enc[a.answer][k] != enc[b.answer][k]]
            if differences != [2 if axis == "second" else 0]:
                raise ValueError("comparison changes the wrong token")


def train(root, binary, arm):
    prepare(root, binary, arm)
    path = base.jobs.train(root, recipe(arm), binary=binary, device=0, checkpoint_every=9)
    return x.capture(path, binary, arm)


def check_weight(curve, paired, plan):
    sizes = [block_size(start // BATCH) // 2 for epoch in plan for start, _ in epoch]
    start, prev = 0, 0
    for row in curve:
        step, goals = int(row["update"]), int(row["targets"])
        if not start < step <= len(sizes) or goals <= prev:
            raise ValueError("invalid training interval")
        if paired:
            added = int(row["interval_mass"]) - (goals - prev)
            if added != sum(sizes[start:step]) or "train_objective" not in row:
                raise ValueError("unexpected counterfactual supervision")
        elif "interval_mass" in row or "train_nll" not in row:
            raise ValueError("unexpected paired loss on control")
        start, prev = step, goals
    if start != len(sizes) or sum(sizes) != 24192:
        raise ValueError("incomplete training")


def verify(record):
    arm, m, curve = record["arm"], record["meta"], record["curve"]
    mode, paired = ARMS[arm]
    if (
        m["settings"] != list(map(str, recipe(arm)))
        or m["lexicon_sha256"] != p.sha(selection())
        or m["device"] != 0
        or m["checkpoint_every"] != 9
        or (int(curve[-1]["transitions"]), int(curve[-1]["targets"])) != x.budget("mix")
    ):
        raise ValueError("wrong training setup")
    examples = [tuple(v.split("\t")) for v in corpus(mode).splitlines()]
    plan = lessons()
    base.audit.inspect_run(m, curve, [], examples, [], "practice", lessons=plan)
    check_weight(curve, paired, plan)
    return x.audit_results(record)


def difference(scores, arm, base_arm):
    def measurement(name):
        return scores[name][1]["final"]["novel", "together"][1]

    n = measurement(arm)
    gain = n - measurement(base_arm)
    preserved = scores[arm][0] - scores[base_arm][0]
    return n, gain, preserved, n >= 96 and gain >= 20 and preserved >= -103


def compare(records):
    if (
        len(records) != len({s["arm"] for s in records})
        or len({s["meta"]["engine_sha256"] for s in records}) != 1
    ):
        raise ValueError("duplicate arm or changed training engine")
    scores = {v["arm"]: x.describe(v, verify) for v in records}
    for arm, ctrl in (
        ("second", "packed"),
        ("packed", "scatter"),
        ("first", "columns"),
        ("mixed", "alternate"),
    ):
        if arm in scores and ctrl in scores:
            print("difference", arm, ctrl, *difference(scores, arm, ctrl))
    return scores


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path, nargs="+")
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--arm", choices=ARMS)
    args = cli.parse_args()
    if args.train:
        if not args.binary or not args.arm or len(args.archive) != 1 or args.archive[0].exists():
            cli.error("specify --binary, --arm and a new archive")
        r.write(args.archive[0], train(args.train, args.binary, args.arm))
    compare([r.read(path) for path in args.archive])
