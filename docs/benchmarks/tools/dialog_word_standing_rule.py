"""Learn an instruction once and apply it to successive unseen pairs."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import chain, product
from pathlib import Path
from threading import Lock

import dialog_word_streams as y

x, d, w, r = y.x, y.d, y.w, y.r
b, n = d.b, d.e.n
SEEDS = x.SEEDS
UPDATES = 2160
AGES = (0, 1, 3, 7, 15)
ROUNDS = 16
# ticks, wait, initial recurrent coefficient, slow compartment, structure learning
SETTINGS = {
    "light": (2, 1, -1, False, False),
    "growth": (2, 1, -1, False, True),
    "plain": (2, 1, -4, False, False),
    "slow": (1, 2, -4, True, False),
    "strong": (1, 2, -10, False, False),
}
ARMS = {
    f"{kind}-{plan}-n{width}": (kind, plan, width)
    for kind, plan, width in product(SETTINGS, ("distinct", "repeat"), (1, 4, 12))
}


def cue(role, name, first):
    return w.Case((str(role + 1) if first else "") + name + "?", name[role] + ".")


def trajectory(role, names):
    return tuple(cue(role, name, j == 0) for j, name in enumerate(names))


def fresh(seed):
    return {
        key: [[cue(role, name, True) for role in range(2)] for name in n.names(seed, pairs)]
        for key, pairs in (("train", r.BALANCED), ("novel", r.HELD))
    }


def inputs(seed, plan, updates):
    if plan not in ("distinct", "repeat"):
        raise ValueError(plan)
    words = n.names(seed, r.BALANCED)
    if plan == "repeat":
        words += [c + c for c in r.LETTERS]
    passes, extra = divmod(12 * updates, len(words))
    if extra:
        raise ValueError("unbalanced name exposure")
    return [word for j in range(passes) for word in w.arrange(words, seed, f"role-pairs/{j}")]


def batches(seed, plan, width, updates=UPDATES):
    if width < 1 or 12 % width:
        raise ValueError("both rules must fit in the batch")
    words = inputs(seed, plan, updates)
    return [
        tuple(
            chain.from_iterable(
                trajectory(role, words[k : k + width])
                for k in range(i, i + 12, width)
                for role in range(2)
            )
        )
        for i in range(0, len(words), 12)
    ]


def settings(seed, spec):
    kind, _, width = spec
    ticks, wait, rec, slow, plastic = SETTINGS[kind]
    opts = w.recipe(seed, 4, core=32, degree=24, ticks=ticks, gate=(rec, 8, -0.5), plastic=plastic)
    if slow:
        opts += ["--slow-state", "0.95", "0.05", "-0.75"]
    if width > 1:
        opts += ["--turns", str(width)]
    return opts + ["--response-wait", str(wait)]


def episodes(seed, ages=AGES, rounds=ROUNDS):
    words = n.names(seed, r.HELD)
    # Both rules see exactly the same word list. Every new pair is used
    # once per column in each of twelve independently permuted panels.
    for i in range(12):
        cols = [w.arrange(words, seed, f"standing-rule/{i}/{j}") for j in range(rounds)]
        for stream in zip(*cols, strict=True):
            yield ("sequence", rounds), stream
    # Identical intermediate tasks and correct answers for the two rules.
    for age in ages:
        for i in range(6):
            prefix = tuple(r.LETTERS[(i + j) % 6] * 2 for j in range(age))
            for word in words:
                yield ("same", age), prefix + (word,)


def requests(rows, cut="intact"):
    for (part, age), items in rows:
        for role in range(2):
            for i, q in enumerate(trajectory(role, items)):
                # For intervention trials, clear a component immediately
                # before the final discriminating pair, never before the cue.
                kind = cut if part == "same" and age > 0 and i == age else "intact"
                yield (
                    "\t".join(
                        (
                            "",
                            "0",
                            kind,
                            q.prompt.encode().hex(),
                            "generate=2",
                            *(("carry",) if i else ()),
                        )
                    )
                    + "\n"
                )


def probe(run, root, binary, rows, cut="intact"):
    path = root / run["arm"] / str(run["seed"]) / "model.nvt"
    if w.engines.digest(path) != run["final"]:
        raise ValueError("wrong network")
    opts = run["settings"]
    ticks, wait = int(opts[5]), int(opts[opts.index("--response-wait") + 1])

    def pack(stream):
        data = bytearray()
        clocks = (
            (5 * j + 4) * ticks + (j + 1) * wait
            for _, seq in rows
            for _ in range(2)
            for j in range(len(seq))
        )
        for line, expected in zip(stream, clocks, strict=True):
            step, a, b1 = map(int, line.split())
            if step != expected or not all(i in range(len(w.SYMBOLS)) for i in (a, b1)):
                raise ValueError("wrong position or output")
            data.extend(d.PAIR.pack(a, b1))
        return bytes(data)

    return dict(
        sha256=run["final"],
        cut=cut,
        **d.paths.replay(
            [binary, "timeline", path, "--response-wait", str(wait)],
            "".join(requests(rows, cut)),
            pack,
        ),
    )


def one(root, binary, name, seed, spec, training, design=settings):
    run = b.run_graph(root, binary, name, seed, fresh(seed), training, design(seed, spec), 4)
    run["sequence"] = probe(run, root, binary, list(episodes(seed)))
    r.write(root / name / str(seed) / "measurements.json.gz", run)
    return run


def train_grid(root, binary, jobs, arms, seeds, design, series, execute, *, resume=False):
    """Queue identifiers only. Construct lessons for active workers, in seed order."""
    root.mkdir(exist_ok=resume)
    # Concurrent requests for the same plan should see the same immutable
    # batches. Bound retained training data independently of the sweep size.
    lessons = lru_cache(maxsize=3)(series)
    lock = Lock()

    def worker(key):
        seed, name = key
        spec = arms[name]
        with lock:
            seq = lessons(seed, *spec[1:])
        return execute(root, binary, name, seed, spec, seq, design)

    with ThreadPoolExecutor(jobs) as pool:
        runs = list(pool.map(worker, product(seeds, arms)))
    return {"version": 1, "engine": w.engines.digest(binary), "runs": runs}


def train(root, binary, jobs, arms=ARMS, seeds=SEEDS, design=settings, series=batches):
    return train_grid(root, binary, jobs, arms, seeds, design, series, one)


def recover(run, obs, rows, cut="intact"):
    if (obs["sha256"], obs["cut"]) != (run["final"], cut):
        raise ValueError("unmatched weights or intervention")
    old = w.decode(run["observations"][-1], b.questions(fresh(run["seed"])))
    raw = d.paths.unpack(obs, d.PAIR, "".join(requests(rows, cut)))

    def answer(ids):
        if not all(i in range(len(w.SYMBOLS)) for i in ids):
            raise ValueError("invalid output ID")
        return "".join(w.SYMBOLS[i] for i in ids)

    replies = iter(map(answer, raw))
    for key, seq in rows:
        branches = [tuple(next(replies, None) for _ in seq) for _ in range(2)]
        if any(None in branch for branch in branches):
            raise ValueError("truncated stream")
        if seq[0][0] != seq[0][1] and any(
            branch[0] != old[cue(role, seq[0], True).prompt] for role, branch in enumerate(branches)
        ):
            raise ValueError("first request differs from isolated question")
        yield key, seq, branches
    if next(replies, None) is not None:
        raise ValueError("surplus answers")


def outcomes(samples):
    c = Counter()
    for (part, age), items, (a, b1) in samples:
        full = True
        for j, (word, u, v) in enumerate(zip(items, a, b1, strict=True), start=1):
            good = (u == word[0] + ".", v == word[1] + ".")
            if part == "sequence":
                c["seen", j] += 1
                c["single", j] += sum(good)
                c["both", j] += all(good)
                c["same", j] += u == v
                c["first", j] += good[0]
                c["second", j] += good[1]
                full &= all(good)
                c["all", j] += full
            elif part == "same":
                if j == age + 1:
                    c["tests", age] += 1
                    c["earlier", age] += full
                    c["final", age] += all(good)
                    c["strict", age] += full and all(good)
                    c["equal", age] += u == v
                else:
                    if word[0] != word[1]:
                        raise ValueError("ambiguous intermediary")
                    full &= all(good)
            else:
                raise ValueError(part)
    return c


def scores(run):
    rows = list(episodes(run["seed"]))
    return outcomes(recover(run, run["sequence"], rows))


def verify(data, arms=ARMS, seeds=SEEDS, design=settings, series=batches):
    out = {}
    tasks = {}
    prior = None
    for (s, k), v in zip(product(seeds, arms), data["runs"], strict=True):
        if s != prior:
            tasks = {}
            prior = s
        spec = arms[k]
        key = spec[1:]
        if key not in tasks:
            tasks[key] = series(s, *key)
        groups = fresh(s)
        stats = b.check_run(data, v, k, s, tasks[key], design(s, spec), 4, groups)
        c = scores(v)
        for part in groups:
            c[part] = stats[-1][part]["complete"]
        if c["strict", 0] != 6 * c["novel"] or c["both", 1] != 12 * c["novel"]:
            raise ValueError("inconsistent independent tests")
        out[s, k] = c
    return out


def describe(data, arms=ARMS, seeds=SEEDS, design=settings, series=batches):
    out = verify(data, arms, seeds, design, series)
    print("arm known novel, both at 1 2 4 8 12 16, full 4 12 16, strict and final by age", *AGES)
    for k in arms:
        c = sum((out[s, k] for s in seeds), Counter())
        print(
            k,
            c["train"],
            c["novel"],
            *(c["both", j] for j in (1, 2, 4, 8, 12, 16)),
            *(c["all", j] for j in (4, 12, 16)),
            *(c[f, t] for f in ("strict", "final") for t in AGES),
        )
    w.costs(data["runs"])
    costs = [v["sequence"]["costs"] for v in data["runs"]]
    print("stream cpu,KiB", sum(a["cpu_s"] for a in costs), max(a["peak_rss_kib"] for a in costs))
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
