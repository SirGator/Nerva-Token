"""Causal control for reallocated contacts on the trained graph, without retraining."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import dialog_word_receptor_feedback as x

p, r, o = x.p, x.r, x.o
BLOCKS = ("feedback", "core:17")
TIMES = (0, 1, 2)


def subset(data, arms=x.ARMS, seeds=x.t.SEEDS):
    runs = []
    for (s, k), v in zip(product(seeds, arms), data["runs"], strict=True):
        if (v["seed"], v["arm"]) != (s, k):
            raise ValueError("unmatched plan")
        if arms[k][2]:
            runs.append(v)
    return runs


def conditions(mode):
    count, lead = p.PREP[mode]
    return tuple(i + count - len(lead) for i in TIMES), lead


def one(run, root, binary, arms=x.ARMS):
    starts, lead = conditions(arms[run["arm"]][1])
    return [o.probe(run, root, binary, starts, TIMES, lead=lead, block=which) for which in BLOCKS]


def train(data, root, binary, jobs, arms=x.ARMS, seeds=x.t.SEEDS):
    with ThreadPoolExecutor(jobs) as pool:
        fs = [pool.submit(one, v, root, binary, arms) for v in subset(data, arms, seeds)]
        return {"engine": p.w.engines.digest(binary), "runs": [f.result() for f in fs]}


def score(data, audit, arms=x.ARMS, seeds=x.t.SEEDS):
    if len(audit["engine"]) != 64:
        raise ValueError("no diagnostic binary")
    costs = []
    result = {}
    for v, rows in zip(subset(data, arms, seeds), audit["runs"], strict=True):
        k, s = v["arm"], v["seed"]
        _, mode, n = arms[k]
        if n * 11 > 384 - n * 11:
            raise ValueError("cannot make an equal-sized control")
        starts, lead = conditions(mode)
        _, full_starts, _ = next(p.conditions(mode))
        base = o.grid(v, v["probes"]["issued"], full_starts, p.DELAYS, lead=lead)
        sets = [o.intersection(base, starts, TIMES)]
        for block, obs in zip(BLOCKS, rows, strict=True):
            raw = o.grid(v, obs, starts, TIMES, lead=lead, block=block)
            costs.append(obs["costs"])
            sets.append(o.intersection(raw, starts, TIMES))
        result[s, k] = sets
    print(
        "seconds CPU KiB",
        sum(c["elapsed_s"] for c in costs),
        sum(c["cpu_s"] for c in costs),
        max(c["peak_rss_kib"] for c in costs),
    )
    print("arm baseline feedback core kept-feedback kept-core")
    for k, (_, _, n) in arms.items():
        if n:
            totals = [0] * 5
            for s in seeds:
                a, b, c = result[s, k]
                totals = [
                    x + y for x, y in zip(totals, map(len, (a, b, c, a & b, a & c)), strict=True)
                ]
            print(k, *totals)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=3)
    v = cli.parse_args()
    base = r.read(v.archive.with_name("receptor-feedback.json.gz"))
    if v.root:
        if not v.binary or v.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(v.archive, train(base, v.root, v.binary, v.jobs))
    score(base, r.read(v.archive))
