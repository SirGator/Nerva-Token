"""Curricula for continuous comparison, with the same direct alphabet and update count."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import dialog_word_stream_length as h

x, d, w, r = h.x, h.d, h.w, h.r
CURRICULA = {
    "near": ("reverse", "near"),
    "span": ("reverse", "all"),
    "equal": ("reverse", "stratified"),
    "linked": ("reverse", "cross"),
    "switch": ("near", "all"),
    "flat": ("stratified", "stratified"),
}
ARMS = {
    f"{kind}-{plan}-n{n}": (kind, plan, n)
    for plan, kind, n in product(CURRICULA, ("light", "growth"), (2, 8))
}


def batches(seed, plan):
    def section(k):
        groups = list(d.e.contrasts(seed, k) if k in d.e.SETUPS else d.check.v.foils(seed, k))
        return d.b.batches_for(groups, seed, "eq", 1224)

    first, second = CURRICULA[plan]
    raw = section(first) + section(second)
    return [x.pair(batch, seed, i) for i, batch in enumerate(raw)]


def settings(seed, spec):
    kind, _, n = spec
    return h.settings(seed, (kind, 2, 1, n))


def train(root, binary, jobs, arms=ARMS, seeds=x.SEEDS, series=batches, design=settings):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        fs = []
        for s in seeds:
            prior = None
            for k, spec in arms.items():
                if prior != spec[1]:
                    seq = series(s, spec[1])
                    prior = spec[1]
                fs.append(pool.submit(h.one, root, binary, k, s, seq, spec, design))
        return {"version": 1, "engine": w.engines.digest(binary), "runs": [q.result() for q in fs]}


def verify(source, arms=ARMS, seeds=x.SEEDS, series=batches, design=settings):
    short = {}
    group = {}
    prior = None
    for (s, k), run in zip(product(seeds, arms), source["runs"], strict=True):
        spec = arms[k]
        if prior != (s, spec[1]):
            seq = series(s, spec[1])
            prior = s, spec[1]
        opts = design(s, spec)
        stats = d.b.check_run(source, run, k, s, seq, opts, 4, d.e.panel(s))
        totals = x.score(run)
        totals["known"] = stats[-1]["train"]["complete"]
        if totals["fresh"] != stats[-1]["novel"]["complete"]:
            raise ValueError("unmatched first probe")
        key = s, spec[1]
        if group.setdefault(key, (run["train"], run["plan"])) != (run["train"], run["plan"]):
            raise ValueError("unmatched lessons")
        short[s, k] = totals
    return short


def controls(data, baseline):
    old = {(v["seed"], v["arm"]): v for v in baseline["runs"]}
    for v in data["runs"]:
        kind, plan, n = ARMS[v["arm"]]
        if plan != "near":
            continue
        v0 = old[v["seed"], f"{kind}-t2-n{n}"]
        if any(v[f] != v0[f] for f in ("train", "plan", "settings", "final")) or any(
            v[f]["records"] != v0[f]["records"] for f in ("turns", "stream")
        ):
            raise ValueError("control does not reproduce")


def describe(data, arms=ARMS, seeds=x.SEEDS, series=batches, design=settings):
    short = verify(data, arms, seeds, series, design)
    long = h.y.describe(
        data, {"engine": data["engine"], "runs": [v["stream"] for v in data["runs"]]}
    )
    print("summary known fresh both always correct all-32 per-start")
    for k in arms:
        by = [long[s, k, 0]["complete", 32] for s in seeds]
        print(
            "summary",
            k,
            *(sum(short[s, k][i] for s in seeds) for i in ("known", "fresh", "both", "always")),
            sum(long[s, k, 0]["correct", j] for s in seeds for j in range(1, 33)),
            sum(by),
            *by,
        )
    w.costs(data["runs"])
    costs = [v["turns"]["costs"] for v in data["runs"]]
    print("turns cpu,KiB", sum(v["cpu_s"] for v in costs), max(v["peak_rss_kib"] for v in costs))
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
    controls(data, r.read(v.archive.with_name("stream-length.json.gz")))
    describe(data)
