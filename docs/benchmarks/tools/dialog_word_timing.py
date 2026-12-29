"""Does allowing the selector time to propagate transfer to the five tasks?"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, product
from pathlib import Path

import dialog_roles as r
import dialog_word_steps as w

SEEDS = range(16530, 16536)
ARMS = {
    "mixed2": ("mixed", 2, 0),
    "mixed21": ("mixed", 2, 1),
    "mixed22": ("mixed", 2, 2),
    "mixed3": ("mixed", 3, 0),
    "round21": ("round", 2, 1),
    "inside2": ("inside", 2, 0),
    "inside21": ("inside", 2, 1),
    "inside22": ("inside", 2, 2),
    "inside3": ("inside", 3, 0),
    "inside4": ("inside", 4, 0),
    "wide21": ("inside", 2, 1),
    "plastic21": ("inside", 2, 1),
    "ordered2": ("ordered", 2, 0),
    "ordered21": ("ordered", 2, 1),
}
# Group sizes are 6, 2, 4, 4 and 8. Five batches cover each task's
# next batch once and each contrast stays together.
GROUPING = ((6, 2, 4, 4, 8), (6, 2, 4, 4, 8), (0, 8, 4, 4, 8), (6, 6, 4, 8, 0), (6, 6, 8, 4, 0))


def rounds(seed, mode):
    if mode in ("mixed", "ordered"):
        return w.curriculum(seed, mode)
    if mode not in ("round", "inside"):
        raise ValueError("unrecognized organization")
    result = []
    for i, batches in enumerate(zip(*(w.lesson(seed, t) for t in w.TASKS), strict=True)):
        if mode == "round":
            group = list(batches)
        else:
            group = []
            queues = [iter(b) for b in batches]
            for row in GROUPING:
                group.append(
                    tuple(next(q) for q, n in zip(queues, row, strict=True) for _ in range(n))
                )
            assert all(next(q, None) is None for q in queues)
        result += w.arrange(group, seed, f"round/{i}")
    return result


def settings(seed, name):
    _, ticks, wait = ARMS[name]
    extra = {"core": 32, "degree": 24} if name == "wide21" else {}
    args = w.recipe(seed, 5, ticks=ticks, plastic=name == "plastic21", **extra)
    if wait:
        args += ["--response-wait", str(wait)]
    return args


def one(root, binary, name, seed):
    mode, _, wait = ARMS[name]
    path = root / name / str(seed)
    run = w.execute(path, binary, rounds(seed, mode), 5, settings(seed, name), save=False)
    obs = w.predict(binary, path / "model.nvt", w.tasks(seed), wait=wait)
    assert obs["sha256"] == run["final"]
    return dict(arm=name, seed=seed, **run, observation=obs)


def train(root, binary, jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(one, root, binary, a, s) for a, s in product(ARMS, SEEDS)]
        return {
            "version": 1,
            "engine": w.engines.digest(binary),
            "runs": [f.result() for f in futures],
        }


def switch_results(seed, obs):
    y = w.decode(obs, w.tasks(seed))
    same = Counter()
    for part in ("train", "novel"):
        for t in ("index", "choose"):
            for group in w.panel(seed)[t, part]:
                for q, v in (group[:2], group[2:]):
                    assert q.prompt[:-1] == v.prompt[:-1]
                    a, b = y[q.prompt], y[v.prompt]
                    same[t, part] += int(a == b)
                    if part == "novel":
                        same[t, "both"] += int(a == q.answer and b == v.answer)
                        if q.answer[0] != v.answer[0]:
                            same[t, "same_first"] += int(a[0] == b[0])
                            same[t, "different_target"] += 1
    return same


def verify(data):
    take = {}
    plans = {}
    for (name, seed), run in zip(product(ARMS, SEEDS), data["runs"], strict=True):
        assert (name, seed) == (run["arm"], run["seed"])
        mode, _ticks, wait = ARMS[name]
        if (seed, mode) not in plans:
            groups = rounds(seed, mode)
            assert all(len(b) == w.BATCH for b in groups)
            assert Counter(chain.from_iterable(groups)) == Counter(
                chain.from_iterable(w.curriculum(seed, "ordered"))
            )
            plans[seed, mode] = list(map(w.sha, w.prepare(groups, 5)))
        assert [run["train"], run["plan"]] == plans[seed, mode]
        assert run["settings"] == settings(seed, name)
        obs = run["observation"]
        assert obs["engine_sha256"] == data["engine"] and obs["sha256"] == run["final"]
        assert obs["options"] == (["raw", "--response-wait", str(wait)] if wait else ["raw"])
        last = run["curve"][-1]
        assert [int(last[k]) for k in ("targets", "transitions", "update")] == [88128, 227664, 1530]
        if name != "plastic21":
            assert int(last["neurons"]) == (54 if name == "wide21" else 38)
        row = w.summarize(seed, obs)
        row["switch"] = switch_results(seed, obs)
        take.setdefault(name, []).append(row)
    return take


def describe(data):
    for name, rows in verify(data).items():
        print(name, end=" ")
        for key in (
            "letter-train",
            "copy-train",
            "copy-novel",
            "index-novel",
            "choose-novel",
            "bind-novel",
        ):
            c = sum((x[key] for x in rows), Counter())
            print(f"{c['exact']}/{c['complete']}", end=" ")
        s = sum((x["switch"] for x in rows), Counter())
        print(
            "same first, both correct",
            [(s[t, "same_first"], s[t, "both"]) for t in ("index", "choose")],
        )
    for group in ("costs", "observation"):
        costs = [run[group] for run in data["runs"]]
        print("cpu,KiB", sum(x["cpu_s"] for x in costs), max(x["peak_rss_kib"] for x in costs))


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
