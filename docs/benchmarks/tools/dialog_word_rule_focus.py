"""Change early verb frequency while keeping every batch, label and contrast pair."""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path

import dialog_word_rule_overlap as z

l, x, r, w = z.l, z.x, z.r, z.w
SEEDS = l.SEEDS
FIRST = 16
PASSES = 128
END = FIRST + PASSES * 8
PLANS = ("one", "late", "mixed", "restricted", "two", "reverse")
ARMS = {name: ("paired", name) for name in PLANS}


def order(seed, plan):
    # a and c are applied to all four ranks. b and d see two ranks each.
    # Counterbalance both the semantic family and the synonym chosen first.
    a = (1 - seed % 2) + 2 * (seed // 2 % 2)
    b, c, d = (a + 1) % 4, (a + 2) % 4, (a + 3) % 4
    m = PASSES
    orders = {
        "one": [a] * m + [b, c, d] * m,
        "late": [b, c, d] * m + [a] * m,
        "mixed": [a, b, c, d] * m,
        "restricted": [b] * m + [c, d, a] * m,
        "two": [a, c] * m + [b, d] * m,
        "reverse": [b, d] * m + [a, c] * m,
    }
    return orders[plan]


def batches(seed, plan):
    baseline = l.batches(seed, "bridge")
    visits = [[] for _ in range(4)]
    for j in range(FIRST, END, 8):
        rows = [q for block in baseline[j : j + 8] for q in block]
        for v in range(4):
            group = [q for q in rows if q.prompt.startswith(l.VERBS[v] + " ")]
            if len(group) != 48:
                raise ValueError("unbalanced verb visit")
            visits[v].append((tuple(group[:24]), tuple(group[24:])))
    result = baseline[:FIRST]
    seen = Counter()
    for v in order(seed, plan):
        result.extend(visits[v][seen[v]])
        seen[v] += 1
    if seen != {v: PASSES for v in range(4)}:
        raise ValueError("incomplete verb schedule")
    return result + baseline[END:]


def settings(seed, spec):
    mode, plan = spec
    if mode != "paired" or plan not in PLANS:
        raise ValueError("paired rank comparison required")
    return z.settings(seed, ("paired", "bridge"))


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


def compare_schedule(seed, series, original):
    if (
        series[:FIRST] != original[:FIRST]
        or series[END:] != original[END:]
        or Counter(series) != Counter(original)
    ):
        raise ValueError("practice differs beyond the order of whole updates")
    for v in l.VERBS:

        def sequence(rows, verb):
            return [batch for batch in rows[FIRST:END] if batch[0].prompt.startswith(verb + " ")]

        if sequence(series, v) != sequence(original, v):
            raise ValueError("different order within one verb")


def verify(data):
    out = {}
    runs = iter(data["runs"])
    for seed in SEEDS:
        baseline = batches(seed, "mixed")
        code, chosen = l.vocabulary(baseline)
        prompts = {q.prompt for batch in baseline for q in batch}
        for content, _, kind, _, _, q in l.contexts(seed):
            if (q.prompt in prompts) != (content == "train" and kind != "test"):
                raise ValueError("unexpected test exposure")
        panel = l.panel(seed)
        for name, spec in ARMS.items():
            run = next(runs, None)
            if run is None or (seed, name) != (run["seed"], run["arm"]):
                raise ValueError("unexpected graph order")
            series = batches(seed, name)
            compare_schedule(seed, series, baseline)
            code.audit(run, series, l.EPOCHS, settings(seed, spec), chosen)
            z.weight(run["curve"], series, "paired")
            for epoch, obs in enumerate(run["observations"], 1):
                outputs = l.lex.decode(obs, code, panel, data["engine"], x.WAIT)
                out[seed, name, epoch] = z.score(seed, "bridge", outputs)
    if next(runs, None) is not None:
        raise ValueError("extra graph")
    return out


def evaluate(by):
    def scores(name):
        return [by[seed, name, l.EPOCHS]["novel", "all"] for seed in SEEDS]

    main = scores("one")
    gains = [a - b for a, b in zip(main, scores("mixed"), strict=True)]
    seen = sum(by[seed, "one", l.EPOCHS]["novel", "seen", "full"] for seed in SEEDS)
    wins = sum(d > 0 for d in gains)
    later = sum(main) - sum(scores("late"))
    ok = sum(main) >= 32 and seen >= 36 and sum(gains) >= 12 and wins >= 3 and later >= 0
    return sum(main), seen, sum(gains), wins, later, ok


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
