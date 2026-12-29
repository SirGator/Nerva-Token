"""Follow the five abilities in the same graph as practice continues."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import dialog_roles as r
import dialog_word_steps as w
import dialog_word_timing as schedule

SEEDS = range(16530, 16533)
ARMS = {
    "small1": (16, 12, 1, False),
    "medium0": (32, 24, 0, False),
    "medium1": (32, 24, 1, False),
    "medium2": (32, 24, 2, False),
    "plastic1": (32, 24, 1, True),
    "large1": (48, 36, 1, False),
}
EPOCHS = 4


def recipe(seed, arm):
    core, degree, wait, plastic = ARMS[arm]
    args = w.recipe(seed, EPOCHS, core=core, degree=degree, ticks=2, plastic=plastic)
    return args + (["--response-wait", str(wait)] if wait else [])


def run(root, binary, name, seed):
    batches = schedule.rounds(seed, "inside") * EPOCHS
    path = root / name / str(seed)
    record = w.execute(path, binary, batches, EPOCHS, recipe(seed, name))
    obs = []
    for epoch in range(1, EPOCHS + 1):
        m, stats = w.freeze(binary, path, epoch)
        obs.append(dict(**w.predict(binary, m, w.tasks(seed), wait=ARMS[name][2]), freeze=stats))
    assert obs[-1]["sha256"] == record["final"]
    return dict(arm=name, seed=seed, **record, observations=obs)


def train(root, binary, jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(run, root, binary, a, s) for a, s in product(ARMS, SEEDS)]
        return {
            "version": 1,
            "engine": w.engines.digest(binary),
            "runs": [f.result() for f in futures],
        }


def verify(data):
    take = {}
    plans = {}
    for (name, seed), run in zip(product(ARMS, SEEDS), data["runs"], strict=True):
        assert (name, seed) == (run["arm"], run["seed"])
        if seed not in plans:
            plans[seed] = list(
                map(w.sha, w.prepare(schedule.rounds(seed, "inside") * EPOCHS, EPOCHS))
            )
        assert [run["train"], run["plan"]] == plans[seed]
        assert run["settings"] == recipe(seed, name)
        assert (
            len(run["observations"]) == EPOCHS and run["final"] == run["observations"][-1]["sha256"]
        )
        assert all(obs["engine_sha256"] == data["engine"] for obs in run["observations"])
        last = run["curve"][-1]
        assert [int(last[k]) for k in ("targets", "transitions", "update")] == [
            88128 * EPOCHS,
            227664 * EPOCHS,
            1530 * EPOCHS,
        ]
        n, _degree, wait, plastic = ARMS[name]
        for c in run["curve"]:
            assert int(c["neurons"]) == 22 + n + int(c["born"])
            if not plastic:
                assert int(c["born"]) == int(c["formed"]) == int(c["pruned"]) == 0
        stats = []
        for obs in run["observations"]:
            assert obs["options"] == (["raw", "--response-wait", str(wait)] if wait else ["raw"])
            value = w.summarize(seed, obs)
            value["cue"] = schedule.switch_results(seed, obs)
            stats.append(value)
        take.setdefault(name, []).append(stats)
    return take


def describe(data):
    for name, runs in verify(data).items():
        print(name)
        for i, col in enumerate(zip(*runs, strict=True)):
            print(i + 1, end=" ")
            for key in (
                "letter-train",
                "copy-novel",
                "index-novel",
                "choose-train",
                "choose-novel",
                "bind-train",
                "bind-novel",
            ):
                c = sum((x[key] for x in col), Counter())
                print(f"{c['exact']}/{c['complete']}", end=" ")
            print(sum(x["cue"]["choose", "both"] for x in col))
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
