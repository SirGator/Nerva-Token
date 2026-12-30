"""Vary only which responses are contrasted. Keep the 51,840 training rows in place."""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path

import dialog_word_rule_overlap as z

l, x, r, w = z.l, z.x, z.r, z.w
SEEDS = l.SEEDS
KINDS = ("rank", "verb", "both-rank", "both-verb")
PLANS = ("progressive", "reverse", "interleaved", "near", "far", "rank", "verb")
ARMS = {name: (name, "bridge") for name in PLANS}


def schedule(plan):
    # Each type appears on both visits to the 12-instruction repertoire.
    a, b, c, d = KINDS
    near = (a, a, b, b)
    far = (c, c, d, d)
    mixed = near + far
    common = mixed * 11 + (a, b, c, d, b, d)
    if plan == "progressive":
        return near * 22 + far * 22 + common
    if plan == "reverse":
        return far * 22 + near * 22 + common
    if plan == "interleaved":
        return mixed * 22 + common
    if plan == "near":
        return near * 67 + (a, b)
    if plan == "far":
        return far * 67 + (c, d)
    if plan in ("rank", "verb"):
        return (plan,) * 270
    raise ValueError(plan)


def layout(seed, index, kind):
    """Match the first-role row for position k to second-role row at k+offset."""
    rows = list(l.instructions(seed, "bridge", index))
    second = {rows[i][1]: i for i in range(1, 8, 2)}
    offset = {"rank": 1, "verb": 0, "both-rank": 3, "both-verb": 2}[kind]
    order = []
    for i in range(0, 8, 2):
        v, k = rows[i]
        j = second[(k + offset) % 4]
        u, h = rows[j]
        if (
            (v + k) % 2
            or not (u + h) % 2
            or (v == u) != (kind == "rank")
            or (h == k) != (kind == "verb")
        ):
            raise ValueError("wrong instruction pairing")
        order.extend((i, j))
    if sorted(order) != list(range(8)):
        raise ValueError("invalid row assignment")
    return tuple(order)


def cycle(seed, plan):
    orders = [layout(seed, i, k) for i, k in enumerate(schedule(plan))]
    if len(orders) * 8 != l.s.UPDATES:
        raise ValueError("unmatched update schedule")
    return "/".join("8@" + ",".join(map(str, order)) for order in orders)


def settings(seed, spec):
    name, lesson = spec
    if lesson != "bridge":
        raise ValueError(lesson)
    return z.settings(seed, ("paired", lesson)) + ["--contrast-order", cycle(seed, name)]


def train(root, binary, jobs, resume=False, arms=ARMS, seeds=SEEDS):
    return x.train_cached(
        root,
        binary,
        jobs,
        arms,
        seeds,
        settings,
        l.batches,
        resume,
        encode=l.vocabulary,
        execute=l.one,
    )


def comparisons(series, order):
    """Full ordered training texts including contents, labels and multiplicities."""
    result = Counter()
    pos = 0
    for segment in order.split("/"):
        n, block = segment.split("@")
        permutation = list(map(int, block.split(",")))
        if sorted(permutation) != list(range(8)) or int(n) != 8:
            raise ValueError("bad contrast order")
        for _ in range(int(n)):
            batch = series[pos]
            pos += 1
            if len(batch) != 24:
                raise ValueError("bad batch width")
            for base in (0, 8, 16):
                for i, j in zip(permutation[::2], permutation[1::2], strict=True):
                    result[batch[base + i], batch[base + j]] += 1
    if pos != len(series):
        raise ValueError("schedule does not cover the updates")
    return result


def verify(data, arms=ARMS, seeds=SEEDS):
    out = {}
    prev = None
    for (seed, name), v in zip(product(seeds, arms), data["runs"], strict=True):
        if (seed, name) != (v["seed"], v["arm"]):
            raise ValueError("wrong experimental cell")
        if seed != prev:
            prev = seed
            series = l.batches(seed, "bridge")
            code, selection = l.vocabulary(series)
            panel = l.panel(seed)
            uniform = comparisons(series, cycle(seed, "interleaved"))
            identity = None
            trained = {q.prompt for batch in series for q in batch}
            for label, _, kind, _, _, q in l.contexts(seed):
                if (q.prompt in trained) != (label == "train" and kind != "test"):
                    raise ValueError("unexpected test exposure")
        args = settings(seed, arms[name])
        code.audit(v, series, l.EPOCHS, args, selection)
        # All pairings stay within the same pair of words, always with
        # opposite requested positions. Thus the active mass is unchanged
        # in every batch, including examples with two identical words.
        z.weight(v["curve"], series, "paired")
        key = (v["train"], v["plan"], v["lexicon"], v["counts"])
        if identity is not None and key != identity:
            raise ValueError("different data or order between arms")
        identity = key
        pairs = comparisons(series, args[-1])
        if sum(n for (a, b), n in pairs.items() if a.answer != b.answer) != 19440:
            raise ValueError("comparison weight")
        if name in PLANS[:3] and pairs != uniform:
            raise ValueError("different contrast tasks")
        for epoch, obs in enumerate(v["observations"], 1):
            decoded = l.lex.decode(obs, code, panel, data["engine"], x.WAIT)
            out[seed, name, epoch] = z.score(seed, "bridge", decoded)
    return out


def evaluate(by, seeds=SEEDS):
    def val(seed, arm, metric):
        return by[seed, arm, l.EPOCHS]["novel", metric]

    def delta(ctrl):
        gains = [val(seed, "progressive", "all") - val(seed, ctrl, "all") for seed in seeds]
        return sum(gains), sum(d > 0 for d in gains)

    seen = sum(by[seed, "progressive", l.EPOCHS]["novel", "seen", "full"] for seed in seeds)
    total = sum(val(seed, "progressive", "all") for seed in seeds)
    d, wins = delta("reverse")
    mix, mix_wins = delta("interleaved")
    return (
        total,
        seen,
        d,
        wins,
        mix,
        mix_wins,
        total >= 32 and seen >= 36 and d >= 12 and wins >= 3 and mix >= 0,
    )


def describe(data):
    out = verify(data)
    print("order epoch | practiced/48 held/48 all/48 | held correct/192 | all/12 by start")
    for name, i in product(ARMS, range(1, l.EPOCHS + 1)):
        c = sum((out[s, name, i] for s in SEEDS), Counter())
        print(
            name,
            i,
            *(c["novel", g, "full"] for g in ("seen", "held")),
            c["novel", "all"],
            c["novel", "held", "correct"],
            *(out[s, name, i]["novel", "all"] for s in SEEDS),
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
