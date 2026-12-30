"""Relearn the same two-letter comparisons over a range of idle intervals."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import dialog_word_distance as d

r, b, w = d.r, d.b, d.w
SEEDS = (16530, 16531, 16532)
# Mode, location, delay list, first update. From "one" through "second"
# the mean delay is one. From "four" through "after" the mean is four.
SHORT = (0, 1, 2)
WIDE = (0, 2, 4, 4, 6, 8)
ARMS = {
    "plain": ("choose", 2, (0,), 1),
    "one": ("choose", 2, (1,), 1),
    "near": ("choose", 2, SHORT, 1),
    "within": ("within", 2, SHORT, 1),
    "outer": ("within", 2, (0, 2), 1),
    "post": ("within", 3, SHORT, 1),
    "second": ("within", 2, (0, 2, 4), 1225),
    "two": ("choose", 2, (2,), 1),
    "four": ("choose", 2, (4,), 1),
    "wide": ("choose", 2, WIDE, 1),
    "spread": ("within", 2, WIDE, 1),
    "edge": ("within", 2, (0, 8), 1),
    "middle": ("within", 2, (2, 4, 6), 1),
    "after": ("within", 3, WIDE, 1),
    "eight": ("choose", 2, (8,), 1),
    "small": ("within", 2, (0, 1), 1),
}


def budget(config):
    _, _, delays, first = config
    blocks, tail = divmod(2449 - first, len(delays))
    if tail or blocks <= 0:
        raise ValueError("incomplete delay series")
    return 24 * blocks * sum(delays)


def plan(seed, arm):
    return setup(seed, ARMS[arm])


def setup(seed, config):
    groups, seq, args = d.check.plan(seed, "A")
    mode, location, delays, start = config
    if budget(config):
        clocks = ",".join(f"{location}:{n}" if n else "0" for n in delays)
        args += ["--input-pauses", mode, clocks, str(start)]
    return groups, seq, args


def one(root, binary, arm, seed, design=plan):
    groups, seq, opts = design(seed, arm)
    run = b.run_graph(root, binary, arm, seed, groups, seq, opts, b.EPOCHS)
    run["timed"] = d.measure(run, root, binary)
    r.write(root / arm / str(seed) / "measurements.json.gz", run)
    return run


def train(root, binary, jobs, arms=ARMS, seeds=SEEDS, design=plan):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        fs = [pool.submit(one, root, binary, a, s, design) for s, a in product(seeds, arms)]
        return {"version": 1, "engine": w.engines.digest(binary), "runs": [f.result() for f in fs]}


def compare(source, previous):
    ref = {v["seed"]: v for v in previous["runs"] if v["arm"] == "near-1"}
    for run in source["runs"]:
        other = ref[run["seed"]]
        for k in ("train", "plan"):
            if run[k] != other[k]:
                raise ValueError("changed prompts or ordering")
        until = 4 if run["arm"] == "plain" else 2 if run["arm"] == "second" else 0
        for a, b_ in zip(run["observations"][:until], other["observations"][:until], strict=True):
            if a["sha256"] != b_["sha256"]:
                raise ValueError("unmatched control trajectory")


def score(source, arms=ARMS, seeds=SEEDS, design=plan):
    observations = {"engine": source["engine"], "runs": [x["timed"] for x in source["runs"]]}
    by, across = d.describe(source, observations, seeds=seeds, arms=arms, plan=design)
    print("summary extra-ticks 0 1 2 3 4 5 6 7 8 12 16 24 32 64 trained* 0-2 0-4 0-8")
    for a, cfg in arms.items():
        own = sum(len(set.intersection(*(by[s, a, n, "intact"] for n in cfg[2]))) for s in seeds)
        print(
            "totals",
            a,
            budget(cfg),
            *(sum(len(by[s, a, n, "intact"]) for s in seeds) for n in d.DELAYS),
            own if cfg[1] == 2 else "-",
            *(sum(across[a, n]) for n in (2, 4, 8)),
        )
    w.costs(source["runs"])
    return by, across


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=3)
    a = cli.parse_args()
    if a.train:
        if not a.binary or a.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(a.archive, train(a.train, a.binary, a.jobs))
    data = r.read(a.archive)
    compare(data, r.read(a.archive.with_name("eq-lessons.json.gz")))
    score(data)
