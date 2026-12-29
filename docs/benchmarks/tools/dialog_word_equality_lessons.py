"""Can practice preserve reversal discrimination while learning the other foils?"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import dialog_roles as r
import dialog_word_binding as b
import dialog_word_equality as e
import dialog_word_names as n
import dialog_word_steps as w

# Equal numbers of true and false judgments per batch. A reshuffle reuses
# exactly the same 24-example batches. No feedback about the test during learning.
PLANS = (
    "near",
    "direct",
    "shuffle",
    "cross",
    "twin",
    "twice",
    "switch",
    "ramp",
    "easy",
    "middle",
    "before",
    "after",
)
ARMS = {f"{kind}-{ticks}": (kind, ticks, wait) for kind, (ticks, wait) in product(PLANS, e.CLOCKS)}
FORMATS = {"middle": "a|b", "before": "|ab", "after": "ab|"}


def render(q, kind):
    if kind not in FORMATS:
        return q

    def mark(name):
        return FORMATS[kind].replace("a", name[0]).replace("b", name[1])

    a, u = q.prompt.split("?")
    return w.Case(mark(a) + "?" + mark(u), q.answer)


def foils(seed, kind):
    names = n.names(seed, r.BALANCED)
    for a in names:
        x, y = a
        neighbors = [u for u in names if u != a and n.relation(a, u) in ("same-first", "same-last")]
        cross = [u for u in names if u != a[::-1] and (x == u[1] or y == u[0])]
        assert len(neighbors) == len(cross) == 4
        if kind == "near":
            pairs = [(a, a[::-1])] * 4 + [(a, u) for u in neighbors]
        elif kind == "cross":
            pairs = (
                [(a, a[::-1])] * 4
                + [(a, u) for u in neighbors + cross]
                + [(a, u) for u in neighbors]
            )
        elif kind == "twin":
            pairs = (
                [(a, a[::-1])] * 3
                + [(a, u) for u in neighbors + cross]
                + [(x + x, y + y), (a, x + x), (a, y + y), (x + x, a), (y + y, a)]
            )
        else:
            raise ValueError(kind)
        for p, q in pairs:
            yield [e.example(p, p), e.example(p, q)]


def batches(seed, kind):
    def series(t, updates):
        groups = list(e.contrasts(seed, t) if t in e.SETUPS else foils(seed, t))
        return b.batches_for(groups, seed, "eq", updates)

    if kind == "direct":
        result = series("near", 2448)
    elif kind == "twice":
        result = series("twin", 2448)
    elif kind == "switch":
        result = series("near", 1224) + series("all", 1224)
    elif kind == "ramp":
        result = (
            series("reverse", 612) + series("near", 600) + series("cross", 624) + series("all", 612)
        )
    elif kind == "easy":
        result = series("all", 1224) + series("near", 1224)
    else:
        later = kind if kind in ("cross", "twin") else "near"
        result = series("reverse", 1224) + series(later, 1224)
    if kind == "shuffle":
        result = w.arrange(result, seed, "eq-mix")
    if kind in FORMATS:
        result = [tuple(render(q, kind) for q in batch) for batch in result]
    return result


def panel(seed, kind):
    return {
        k: [[render(q, kind) for q in g] for g in groups] for k, groups in e.panel(seed).items()
    }


def settings(seed, arm):
    _, ticks, wait = ARMS[arm]
    return w.recipe(seed, 4, core=32, degree=24, ticks=ticks) + ["--response-wait", str(wait)]


def one(root, binary, arm, seed):
    kind = ARMS[arm][0]
    return b.run_graph(
        root,
        binary,
        arm,
        seed,
        panel(seed, kind),
        batches(seed, kind),
        settings(seed, arm),
        b.EPOCHS,
    )


def train(root, binary, jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(one, root, binary, a, s) for a, s in product(ARMS, b.SEEDS)]
        return {
            "version": 1,
            "engine": w.engines.digest(binary),
            "runs": [f.result() for f in futures],
        }


def verify(data):
    take = {}
    plans = {}
    for (arm, seed), run in zip(product(ARMS, b.SEEDS), data["runs"], strict=True):
        kind = ARMS[arm][0]
        if (seed, kind) not in plans:
            plans[seed, kind] = batches(seed, kind)
        g = panel(seed, kind)
        stats = b.check_run(
            data, run, arm, seed, plans[seed, kind], settings(seed, arm), b.EPOCHS, g
        )
        plain = e.panel(seed)
        for t, obs in zip(stats, run["observations"], strict=True):
            y = w.decode(obs, b.questions(g))
            z = {q.prompt: y[render(q, kind).prompt] for q in b.questions(plain)}
            for part, groups in plain.items():
                values = e.metrics(groups, z)
                assert values["complete"] == t[part]["complete"]
                t[part] = values
        take.setdefault(arm, []).append(stats)
    return take


def describe(data):
    print(
        "arm known same/complete/reverse, novel same/reverse/same-first/same-last/different, complete at 612/1224/1836/2448"
    )
    for mode, runs in verify(data).items():
        a, x = (b.aggregate(runs, part) for part in ("train", "novel"))
        print(
            mode,
            a["same"],
            a["complete"],
            a["reverse"],
            x["same"],
            *(x[k] for k in e.CATEGORIES),
            *(b.aggregate(runs, "novel", i)["complete"] for i in range(4)),
        )
    w.costs(data["runs"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=5)
    args = cli.parse_args()
    if args.train:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        d = train(args.train, args.binary, args.jobs)
        r.write(args.archive, d)
    describe(r.read(args.archive))
