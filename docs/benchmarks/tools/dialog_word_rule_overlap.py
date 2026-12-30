"""Vary synonym overlap while preserving every word, target position and graph budget."""

import argparse
from collections import Counter
from itertools import chain, product
from pathlib import Path

import dialog_word_rule_combinations as l

x, r, w = l.x, l.r, l.w
SEEDS = l.SEEDS
REFERENCE = Path(__file__).resolve().parents[1] / "dialog-words/rule-combinations.json.gz"
PLANS = ("bridge", "first", "second")
MODES = ("plain", "paired")
BASE = "plain-bridge"
ARMS = {f"{mode}-{plan}": (mode, plan) for plan, mode in product(PLANS, MODES)}
NEW = {name: spec for name, spec in ARMS.items() if name != BASE}


def instructions(seed, plan, index):
    if plan == "bridge":
        yield from l.instructions(seed, plan, index)
        return
    if plan not in PLANS:
        raise ValueError(plan)
    # The first visit is identical. In the next visit replace only
    # position words that refer to the SAME item as the original.
    missing = PLANS.index(plan) - 1
    for v, bit in product(range(4), range(2)):
        shift = 2 if bit != missing and index % 2 else 0
        yield v, (v + bit + shift) % 4


def batches(seed, plan, n=l.s.UPDATES):
    return l.batches(seed, plan, n, choose=instructions)


def settings(seed, spec):
    mode, plan = spec
    if mode not in MODES or plan not in PLANS:
        raise ValueError(spec)
    args = l.settings(seed, ("fast", "bridge"))
    return args + (["--contrast-prefix", "1", "1", "1"] if mode == "paired" else [])


def train(root, binary, jobs, resume=False):
    return x.train_cached(
        root,
        binary,
        jobs,
        NEW,
        SEEDS,
        settings,
        batches,
        resume,
        encode=l.vocabulary,
        execute=l.one,
    )


def held(seed, plan):
    practiced = set(chain(instructions(seed, plan, 0), instructions(seed, plan, 1)))
    return set(product(range(4), repeat=2)) - practiced


def groups(seed, plan):
    unknown = held(seed, plan)
    by = {"held": unknown, "seen": set(product(range(4), repeat=2)) - unknown}
    for alternate in PLANS[1:]:
        if plan in ("bridge", alternate):
            by[alternate] = held(seed, "bridge") & held(seed, alternate)
    return by


def score(seed, plan, outputs, *, instruction_seed=None):
    split = groups(seed if instruction_seed is None else instruction_seed, plan)
    counts = Counter()
    for label, rows in l.contents(seed).items():
        for words in rows:
            good = {}
            for v, k in product(range(4), repeat=2):
                q = l.item(words, v, k)
                good[v, k] = outputs[q.prompt] == q.answer
            for name, subset in split.items():
                n = sum(good[t] for t in subset)
                counts[label, name, "correct"] += n
                counts[label, name, "full"] += n == len(subset)
            counts[label, "all"] += all(good.values())
    return counts


def weight(curve, series, mode):
    i = prev = 0
    for row in curve:
        j = int(row["update"])
        mass = int(row["targets"])
        if not i < j <= len(series) or mass != 48 * j:
            raise ValueError("wrong number of updates or labels")
        if mode == "paired":
            n = sum(
                a.answer != b.answer
                for batch in series[i:j]
                for a, b in zip(batch[::2], batch[1::2], strict=True)
            )
            if int(row["interval_mass"]) != mass - prev + n or "train_objective" not in row:
                raise ValueError("wrong comparison weight")
        elif "interval_mass" in row or "train_nll" not in row:
            raise ValueError("unexpected contrast weight")
        prev, i = mass, j
    if i != len(series):
        raise ValueError("incomplete learning curve")


def verify(data, reference):
    if data["engine"] != reference["engine"]:
        raise ValueError("reference implementation changed")
    old = [v for v in reference["runs"] if v["arm"] == "fast-bridge"]
    rows = chain(
        zip(product(SEEDS, [BASE]), old, strict=True),
        zip(product(SEEDS, NEW), data["runs"], strict=True),
    )
    out = {}
    same = None
    for (seed, arm), v in rows:
        mode, plan = ARMS[arm]
        if (seed, "fast-bridge" if arm == BASE else arm) != (v["seed"], v["arm"]):
            raise ValueError("unexpected graph")
        series = batches(seed, plan)
        code, selection = l.vocabulary(series)
        code.audit(v, series, l.EPOCHS, settings(seed, (mode, plan)), selection)
        weight(v["curve"], series, mode)
        identity = (code.vocab, v["counts"], v["curve"][-1]["transitions"])
        if same is not None and same != identity:
            raise ValueError("incomparable representations or exposure")
        same = identity
        practice = {q.prompt for q in chain.from_iterable(series)}
        forbidden = held(seed, plan)
        for label, _, _, a, b, q in l.contexts(seed):
            if (q.prompt in practice) != (label == "train" and (a, b) not in forbidden):
                raise ValueError("changed generalization split")
        qs = l.panel(seed)
        for epoch, obs in enumerate(v["observations"], 1):
            actual = l.lex.decode(obs, code, qs, data["engine"], x.WAIT)
            out[seed, arm, epoch] = score(seed, plan, actual)
    return out


def evaluate(by, mode):
    def totals(seed, ctrl):
        return sum(
            by[seed, f"{mode}-" + ("bridge" if ctrl else k), l.EPOCHS]["novel", k, "full"]
            for k in PLANS[1:]
        )

    changes = [totals(seed, False) - totals(seed, True) for seed in SEEDS]
    familiar = sum(
        by[seed, f"{mode}-{k}", l.EPOCHS]["novel", "seen", "full"]
        for seed, k in product(SEEDS, PLANS[1:])
    )
    wins = sum(v > 0 for v in changes)
    base = sum(totals(seed, True) for seed in SEEDS)
    return (
        base,
        base + sum(changes),
        wins,
        familiar,
        sum(changes) >= 24 and wins >= 3 and familiar >= 72,
    )


def describe(data, reference):
    by = verify(data, reference)
    print("arm epoch content seen held full16 common-first common-second")
    for name in ARMS:
        for i in range(1, l.EPOCHS + 1):
            counts = sum((by[seed, name, i] for seed in SEEDS), Counter())
            for label in ("train", "novel"):
                print(
                    name,
                    i,
                    label,
                    *(
                        counts[label, k, stat]
                        for k in ("seen", "held")
                        for stat in ("correct", "full")
                    ),
                    counts[label, "all"],
                    *(counts[label, k, "full"] for k in PLANS[1:]),
                )
        print("graph", name, *(by[seed, name, l.EPOCHS]["novel", "all"] for seed in SEEDS))
    for mode in MODES:
        print("decision", mode, *evaluate(by, mode))
    w.costs(data["runs"])
    return by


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
    describe(r.read(args.archive), r.read(REFERENCE))
