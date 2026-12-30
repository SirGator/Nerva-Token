"""Can a changed cue replace the prior rule while repeated cues preserve it?"""

import argparse
from collections import Counter
from itertools import chain, pairwise, product
from pathlib import Path

import dialog_word_standing_rule as s

w, d, b, r = s.w, s.d, s.b, s.r
SEEDS = s.SEEDS
WIDTH = 6
POLICIES = tuple(product(range(2), repeat=2))
THREE = tuple(product(range(2), repeat=3))
PLANS = ("once", "again", "change", "variable", "three")
MODELS = ("growth", "light", "feedback", "plain")
ARMS = {f"{kind}-{plan}": (kind, plan) for plan, kind in product(PLANS, MODELS)}


def turns(names, at, roles):
    if (
        len(roles) != len(at)
        or not at
        or at[0] != 0
        or any(a >= b1 for a, b1 in pairwise(at))
        or at[-1] >= len(names)
    ):
        raise ValueError("unmatched instruction slots")
    changes = dict(zip(at, roles, strict=True))
    out = []
    for j, word in enumerate(names):
        if j in changes:
            role = changes[j]
        out.append(s.cue(role, word, j in changes))
    return tuple(out)


def lesson(plan, step, seed):
    if plan == "once":
        return (0,), ((0,), (1,), (1,), (0,))
    if plan == "again":
        return (0, 3), ((0, 0), (1, 1), (1, 1), (0, 0))
    if plan == "change":
        return (0, 3), POLICIES
    if plan == "variable":
        return (0, w.arrange(range(1, 6), seed, f"rule-switch/{step // 5}")[step % 5]), POLICIES
    if plan == "three":
        # Each batch is balanced at each cue and over each pair of cues.
        return (0, 2, 4), tuple(row for row in THREE if sum(row) % 2 == step % 2)
    raise ValueError(plan)


def batches(seed, plan, updates=s.UPDATES):
    if updates % 2:
        raise ValueError("need paired steps")
    words = s.inputs(seed, "distinct", updates // 2)
    out = []
    for i in range(updates):
        names = words[WIDTH * i : WIDTH * (i + 1)]
        at, policies = lesson(plan, i, seed)
        out.append(tuple(chain.from_iterable(turns(names, at, p) for p in policies)))
    return out


def settings(seed, spec):
    kind, _ = spec
    base = "growth" if kind == "feedback" else kind
    opts = s.settings(seed, (base, "distinct", WIDTH))
    if kind == "feedback":
        opts += ["--input-feedback", "4"]
    return opts


def cases(seed, ages=s.AGES):
    names = s.n.names(seed, r.HELD)
    for age in ages:
        for i in range(6):
            prefix = tuple(r.LETTERS[(i + j) % 6] * 2 for j in range(3 + age))
            for last in names:
                yield "neutral", age, prefix + (last,), (0, 3), POLICIES
    for i in range(3):
        cols = [w.arrange(names, seed, f"rule-changes/{i}/{j}") for j in range(9)]
        for row in zip(*cols, strict=True):
            yield "triple", 0, row, (0, 3, 6), THREE


def requests(panel):
    for _, _, words, at, choices in panel:
        for rule in choices:
            for j, q in enumerate(turns(words, at, rule)):
                yield (
                    "\t".join(
                        (
                            "",
                            "0",
                            "intact",
                            q.prompt.encode().hex(),
                            "generate=2",
                            *(("carry",) if j else ()),
                        )
                    )
                    + "\n"
                )


def clocks(panel, ticks, wait):
    for _, _, words, at, choices in panel:
        for _ in choices:
            for j in range(len(words)):
                yield (5 * j + 3 + sum(a <= j for a in at)) * ticks + (j + 1) * wait


def probe(run, root, binary):
    path = root / run["arm"] / str(run["seed"]) / "model.nvt"
    if w.engines.digest(path) != run["final"]:
        raise ValueError("wrong checkpoint")
    panel = list(cases(run["seed"]))
    args = run["settings"]
    ticks, wait = int(args[5]), int(args[args.index("--response-wait") + 1])

    def pack(stream):
        data = bytearray()
        for row, expected in zip(stream, clocks(panel, ticks, wait), strict=True):
            step, a, b1 = map(int, row.split())
            if step != expected or not all(i in range(len(w.SYMBOLS)) for i in (a, b1)):
                raise ValueError("wrong answer clock or alphabet")
            data.extend(d.PAIR.pack(a, b1))
        return bytes(data)

    return dict(
        sha256=run["final"],
        **d.paths.replay(
            [binary, "timeline", path, "--response-wait", str(wait)], "".join(requests(panel)), pack
        ),
    )


def one(root, binary, name, seed, spec, training, design=settings):
    run = b.run_graph(root, binary, name, seed, s.fresh(seed), training, design(seed, spec), 4)
    run["sequence"] = s.probe(run, root, binary, list(s.episodes(seed)))
    run["changes"] = probe(run, root, binary)
    r.write(root / name / str(seed) / "measurements.json.gz", run)
    return run


def train(root, binary, jobs, arms=ARMS, seeds=SEEDS, design=settings, series=batches):
    return s.train_grid(root, binary, jobs, arms, seeds, design, series, one)


def recover(run, obs):
    if obs["sha256"] != run["final"]:
        raise ValueError("wrong checkpoint")
    panel = list(cases(run["seed"]))
    rows = d.paths.unpack(obs, d.PAIR, "".join(requests(panel)))

    def answer():
        ids = next(rows, None)
        if ids is None or any(i >= len(w.SYMBOLS) for i in ids):
            raise ValueError("missing or invalid answer")
        return "".join(w.SYMBOLS[i] for i in ids)

    old = w.decode(run["observations"][-1], b.questions(s.fresh(run["seed"])))
    for kind, age, words, at, choices in panel:
        observed = {p: [answer() for _ in words] for p in choices}
        for p, replies in observed.items():
            first = s.cue(p[0], words[0], True)
            if kind == "triple" and old[first.prompt] != replies[0]:
                raise ValueError("first request differs from isolated question")
            for j, offset in enumerate(at[1:], 1):
                for other in choices:
                    if other[:j] == p[:j] and replies[:offset] != observed[other][:offset]:
                        raise ValueError("future instructions affected previous answers")
        yield kind, age, words, at, observed
    if next(rows, None) is not None:
        raise ValueError("extra answers")


def outcomes(samples):
    c = Counter()
    for kind, age, words, at, observed in samples:
        full = {}
        for p, replies in observed.items():
            trial = turns(words, at, p)
            hits = [q.answer == y for q, y in zip(trial, replies, strict=True)]
            full[p] = all(hits)
            if kind == "neutral":
                label = "stay" if p[0] == p[1] else "flip"
                c[label + "-hit", age] += hits[-1]
                c[label + "-prefix", age] += all(hits[:-1])
                c[label + "-old", age] += replies[-1] == words[-1][p[0]] + "."
            elif kind == "triple":
                c["full", p] += all(hits)
                for j, ok in enumerate(hits, 1):
                    c["round", j] += ok
            else:
                raise ValueError(kind)
        if kind == "neutral":
            if set(full) != set(POLICIES):
                raise ValueError("missing same or revised decision")
            c["steady", age] += full[0, 0] and full[1, 1]
            c["revised", age] += full[0, 1] and full[1, 0]
            c["four", age] += all(full.values())
        else:
            if set(full) != set(THREE):
                raise ValueError("missing triple")
            c["eight"] += all(full.values())
            c["triple"] += sum(full.values())
    return c


def scores(run):
    a = outcomes(recover(run, run["changes"]))
    a.update(s.scores(run))
    return a


def verify(data, arms=ARMS, seeds=SEEDS, design=settings, series=batches):
    out = {}
    prior = None
    for (seed, k), v in zip(product(seeds, arms), data["runs"], strict=True):
        spec = arms[k]
        if prior != (seed, spec[1]):
            seq = series(seed, spec[1])
            prior = seed, spec[1]
        stats = b.check_run(data, v, k, seed, seq, design(seed, spec), 4, s.fresh(seed))
        c = scores(v)
        c["novel"] = stats[-1]["novel"]["complete"]
        if c["both", 1] != 12 * c["novel"]:
            raise ValueError("unmatched first decisions")
        out[seed, k] = c
    return out


def describe(data, arms=ARMS, seeds=SEEDS, design=settings, series=batches):
    out = verify(data, arms, seeds, design, series)
    print(
        "arm fresh keep-neutral keep-16 triple eight all-four-by-age steady-15 revised-15 old-errors-15"
    )
    for k in arms:
        c = sum((out[seed, k] for seed in seeds), Counter())
        print(
            k,
            c["novel"],
            c["strict", 15],
            c["all", 16],
            c["triple"],
            c["eight"],
            *(c["four", a] for a in s.AGES),
            c["steady", 15],
            c["revised", 15],
            c["flip-old", 15],
        )
    w.costs(data["runs"])
    for field in ("sequence", "changes"):
        costs = [v[field]["costs"] for v in data["runs"]]
        print(
            field, "cpu,KiB", sum(a["cpu_s"] for a in costs), max(a["peak_rss_kib"] for a in costs)
        )
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=3)
    v = cli.parse_args()
    if v.train:
        if not v.binary or v.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(v.archive, train(v.train, v.binary, v.jobs))
    describe(r.read(v.archive))
