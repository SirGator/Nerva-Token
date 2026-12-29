"""Separate spelling, the final period and interleaving in a small graph."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, product
from pathlib import Path

import dialog_roles as r
import dialog_word_steps as w

SEEDS = range(16530, 16536)
ARMS = ("serial", "batches", "within", "warm", "pure", "no_stop", "no_query", "wide")
EPOCHS = 5


def lessons(seed, arm):
    letters = list(w.lesson(seed, "letter"))
    copies = list(w.lesson(seed, "copy")) * 4
    if arm == "pure":
        return list(w.lesson(seed, "copy")) * 5
    if arm == "serial":
        return letters + copies
    if arm == "batches":
        return w.arrange(letters + copies, seed, "batches")
    # Keep whole sets of six letters and both orientations of every
    # pair intact. The four portions together cover exactly the same rows.
    start = 153 if arm == "warm" else 0
    schedule = letters[:start]
    a = iter(chain.from_iterable(letters[start:]))
    b = iter(chain.from_iterable(copies))
    pattern = [6, 0, 6, 0, 6, 0, 6, 0, 0] if start else [6, 6, 6, 6, 0]
    for _ in range((len(letters) + len(copies) - start) // len(pattern)):
        for count in pattern:
            schedule.append(
                tuple([next(a) for _ in range(count)] + [next(b) for _ in range(w.BATCH - count)])
            )
    assert next(a, None) is None and next(b, None) is None
    if arm in ("no_stop", "no_query"):
        return [tuple(transform(q, arm) for q in batch) for batch in schedule]
    return schedule


def transform(q, arm):
    return w.Case(
        q.prompt[:-1] if arm == "no_query" else q.prompt,
        q.answer[:-1] if arm == "no_stop" else q.answer,
    )


def panel(seed, arm):
    return {
        f"{t}-{k}": [[transform(q, arm) for q in group] for group in groups]
        for (t, k), groups in w.panel(seed).items()
        if t in ("letter", "copy")
    }


def cases(seed, arm):
    return [q for groups in panel(seed, arm).values() for group in groups for q in group]


def one(root, binary, arm, seed, *, epochs=EPOCHS, params=None, batches=None):
    if params is None:
        params = {"core": 32, "degree": 24} if arm == "wide" else {}
    target = root / arm / str(seed)
    if batches is None:
        batches = lessons(seed, arm)
    settings = w.recipe(seed, epochs, **params)
    run = w.execute(target, binary, batches, epochs, settings)
    obs = []
    for epoch in range(1, epochs + 1):
        path, stats = w.freeze(binary, target, epoch)
        obs.append(dict(**w.predict(binary, path, cases(seed, arm)), freeze=stats))
    assert obs[-1]["sha256"] == run["final"]
    return dict(arm=arm, seed=seed, **run, observations=obs)


def train(root, binary, jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(one, root, binary, arm, seed) for arm, seed in product(ARMS, SEEDS)]
        return {
            "version": 1,
            "engine": w.engines.digest(binary),
            "runs": [f.result() for f in futures],
        }


def evaluate(seed, arm, d):
    output = w.decode(d, cases(seed, arm))
    result = {}
    for key, groups in panel(seed, arm).items():
        c = Counter()
        for group in groups:
            spelling = exact = 0
            for q in group:
                name = q.prompt.rstrip("?")
                y = output[q.prompt]
                hit = y[: len(name)] == name
                spelling += hit
                exact += y == q.answer
                c.update(
                    n=1,
                    first=y[0] == name[0],
                    word=hit,
                    exact=y == q.answer,
                    second=len(name) == 2 and y[1] == name[1],
                    early=len(name) == 2 and y[1] == ".",
                    doubled=len(name) == 2 and y[:2] == name[0] * 2,
                )
            c.update(groups=1, complete=exact == len(group), spelling=spelling == len(group))
        result[key] = c
    return result


def verify(data):
    buckets = {}
    for (arm, seed), run in zip(product(ARMS, SEEDS), data["runs"], strict=True):
        assert (arm, seed) == (run["arm"], run["seed"])
        batches = lessons(seed, arm)
        text, plan = w.prepare(batches, EPOCHS)
        assert [w.sha(text), w.sha(plan)] == [run["train"], run["plan"]]
        assert all(obs["engine_sha256"] == data["engine"] for obs in run["observations"])
        assert (
            len(run["observations"]) == EPOCHS and run["final"] == run["observations"][-1]["sha256"]
        )
        args = {"core": 32, "degree": 24} if arm == "wide" else {}
        assert run["settings"] == w.recipe(seed, EPOCHS, **args)
        if arm not in ("pure", "no_stop", "no_query"):
            assert Counter(chain.from_iterable(batches)) == Counter(
                chain.from_iterable(lessons(seed, "serial"))
            )
        last = run["curve"][-1]
        assert int(last["targets"]) == sum(q.limit for q in chain.from_iterable(batches))
        assert int(last["transitions"]) == sum(
            len(q.prompt) + q.limit - 1 for q in chain.from_iterable(batches)
        )
        assert int(last["update"]) == len(batches)
        buckets.setdefault(arm, []).append([evaluate(seed, arm, o) for o in run["observations"]])
    return buckets


def describe(data):
    for arm, rows in verify(data).items():
        print(arm)
        for i, col in enumerate(zip(*rows, strict=True)):
            let, seen, new = [
                sum((x[k] for x in col), Counter())
                for k in ("letter-train", "copy-train", "copy-novel")
            ]
            print(
                i + 1,
                let["first"],
                let["exact"],
                seen["exact"],
                new["first"],
                new["second"],
                new["word"],
                new["exact"],
                new["complete"],
                new["doubled"],
                new["early"],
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
