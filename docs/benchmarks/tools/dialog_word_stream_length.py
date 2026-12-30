"""Vary only the number of consecutive trials per training sequence."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import dialog_word_streams as y

x, d, w, r = y.x, y.d, y.w, y.r
MODELS = (("light", 2, 1), ("default", 2, 1), ("slow", 1, 2), ("growth", 2, 1))
LENGTHS = (2, 4, 8, 24)
ARMS = {
    f"{kind}-t{ticks}-n{n}": (kind, ticks, wait, n)
    for (kind, ticks, wait), n in product(MODELS, LENGTHS)
}


def settings(seed, spec):
    kind, t, wait, n = spec
    if kind != "growth":
        return x.settings(seed, spec)
    return x.settings(seed, ("light", t, wait, n), plastic=True)


def one(root, binary, name, seed, training, spec, design=settings):
    run = d.b.run_graph(
        root, binary, name, seed, d.e.panel(seed), training, design(seed, spec), d.b.EPOCHS
    )
    run["turns"] = x.probe(run, root, binary)
    run["stream"] = y.measure(run, root, binary)
    r.write(root / name / str(seed) / "measurements.json.gz", run)
    return run


def train(root, binary, jobs, arms=ARMS, seeds=x.SEEDS, design=settings, series=x.batches):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        fs = []
        for s in seeds:
            seq = series(s)
            for k, spec in arms.items():
                fs.append(pool.submit(one, root, binary, k, s, seq, spec, design))
        return {"version": 1, "engine": w.engines.digest(binary), "runs": [q.result() for q in fs]}


def controls(data, baseline, episodes):
    matching = {
        (v["seed"], v["arm"]): (v, z)
        for v, z in zip(baseline["runs"], episodes["runs"], strict=True)
    }
    expected = {
        (s, f"{kind}-t{t}-n2") for s in x.SEEDS for kind, t, _ in MODELS if kind != "growth"
    }
    for run in data["runs"]:
        k = run["seed"], run["arm"]
        if k not in expected:
            continue
        expected.remove(k)
        v, stream = matching[k]
        if (
            any(run[f] != v[f] for f in ("train", "plan", "settings", "final"))
            or run["turns"]["records"] != v["turns"]["records"]
            or run["stream"]["records"] != stream["records"]
        ):
            raise ValueError("two-round control did not reproduce")
    if expected:
        raise ValueError("missing two-round control")


def describe(data, arms=ARMS, seeds=x.SEEDS, design=settings, series=x.batches):
    short = x.describe(data, arms, seeds, design=design, series=series)
    long = y.describe(data, {"engine": data["engine"], "runs": [v["stream"] for v in data["runs"]]})
    for k in arms:
        print("complete", k, *(long[s, k, 0]["complete", 32] for s in seeds))
    return short, long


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
    data = r.read(v.archive)
    controls(
        data,
        r.read(v.archive.with_name("turns.json.gz")),
        r.read(v.archive.with_name("streams.json.gz")),
    )
    describe(data)
