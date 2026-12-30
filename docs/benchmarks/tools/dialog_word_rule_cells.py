"""Exchange one recurrent cell in both directions, with the full interior as a control."""

import argparse
import struct
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import dialog_word_rule_order as d
import dialog_word_single_cells as unit

r, p, t = d.r, d.paths, d.tx
COHORT = ("plain-stages", "back4-shuffle", "back12-shuffle")
PROBE = struct.Struct("<Q")


def panel(run, choice="single"):
    for key, time, line in d.exchanges(run["seed"], *d.timing(run)):
        yield key, time, line.rstrip("\n") + "\t" + choice + "\n"


def ids(record, run):
    values = [v[0] for v in p.unpack(record, PROBE, "")]
    if (
        len(set(values)) != len(values)
        or any(v < 2 * d.N for v in values)
        or len(values) + 2 * d.N != int(run["curve"][-1]["neurons"])
    ):
        raise ValueError("invalid core inventory")
    return values


def measure(run, root, binary):
    seed = run["seed"]
    path = root / run["arm"] / str(seed) / "model.nvt"
    if d.w.engines.digest(path) != run["final"]:
        raise ValueError("wrong endpoint")

    def getids(lines):
        width = int(run["curve"][-1]["neurons"]) - 2 * d.N
        core = d.pop.read_graph(lines, d.N, width, None)[3]
        return b"".join(PROBE.pack(i) for i in core)

    cells = p.replay([binary, "population", path], "", getids)
    labels = unit.labels(ids(cells, run))
    return {
        "seed": seed,
        "arm": run["arm"],
        "sha256": run["final"],
        "cells": cells,
        "probe": replay(binary, path, list(panel(run)), labels),
    }


def replay(binary, path, grid, labels):
    def winners(lines):
        a = bytearray()
        for ((_, ticks, _), tag), line in zip(product(grid, labels), lines, strict=True):
            actual, index, *scores = line.split()
            if (int(actual), index, len(scores)) != (ticks, tag, d.N):
                raise ValueError("wrong cell intervention or clock")
            a.append(t.paths.y.x.winner(t.paths.y.x.finite(list(map(float, scores)))))
        return bytes(a)

    return p.replay([binary, "transfer", path], d.stimulus(grid), winners)


def study(runs, root, binary, jobs):
    with ThreadPoolExecutor(jobs) as pool:
        return {
            "engine": d.w.engines.digest(binary),
            "runs": list(pool.map(lambda v: measure(v, root, binary), runs)),
        }


def score_rows(values, base, cells):
    if (
        len(values) != 2 * len(cells) + 4
        or values[:4] != tuple(base[k] for k in (0, 15, 2, 13))
        or max(values) >= d.N
    ):
        raise ValueError("single-cell control differs from group experiment")
    if values[0] == values[1]:
        raise ValueError("need opposite decisions")
    switched = values[1], values[0]
    c = Counter(eligible=1, whole=int(values[2:4] == switched))
    good = [i for j, i in enumerate(cells, 2) if values[2 * j : 2 * j + 2] == switched]
    c["any"] = int(bool(good))
    c["multiple"] = int(len(good) > 1)
    c.update(good)
    return c


def scores(run, base, obs):
    if (run["seed"], run["arm"], run["final"]) != (obs["seed"], obs["arm"], obs["sha256"]):
        raise ValueError("unmatched endpoint")
    refs = d.stimulus(d.exchanges(run["seed"], *d.timing(run)))
    controls = p.unpack(base["exchange"], t.paths.WIN, refs)
    cells = ids(obs["cells"], run)
    fmt = struct.Struct(f"<{4 + 2 * len(cells)}B")
    votes = p.unpack(obs["probe"], fmt, d.stimulus(panel(run)))
    results = {}
    for ((age, _), c, _, _), values, old in zip(d.aligned(run, base), votes, controls, strict=True):
        if values[:4] != tuple(old[k] for k in (0, 15, 2, 13)) or max(values) >= d.N:
            raise ValueError("invalid control")
        group = results.setdefault(age, Counter())
        if c["correct"]:
            group.update(score_rows(values, old, cells))
    return cells, results


def describe(source, reference, obs, cohort=COHORT):
    if len(obs["engine"]) != 64:
        raise ValueError("missing instrument")
    runs = [v for v in source["runs"] if v["arm"] in cohort]
    controls = [v for v in reference["runs"] if v["arm"] in cohort]
    costs = []
    print("arm seed age eligible whole any multiple top-id top-count")
    for v, m, a in zip(runs, controls, obs["runs"], strict=True):
        cells, counts = scores(v, m, a)
        for age, c in counts.items():
            top = max(cells, key=lambda j: c[j])
            print(
                v["arm"],
                v["seed"],
                age,
                *(c[g] for g in ("eligible", "whole", "any", "multiple")),
                top if c[top] else "-",
                c[top],
            )
        costs.extend(a[k]["costs"] for k in ("cells", "probe"))
    print(
        "CPU-s and peak KiB", sum(a["cpu_s"] for a in costs), max(a["peak_rss_kib"] for a in costs)
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=3)
    v = cli.parse_args()
    base = r.read(v.archive.with_name("rule-spacing.json.gz"))
    control = r.read(v.archive.with_name("rule-spacing-order.json.gz"))
    if v.root:
        if not v.binary or v.archive.exists():
            cli.error("specify --binary and a fresh destination")
        selected = [a for a in base["runs"] if a["arm"] in COHORT]
        r.write(v.archive, study(selected, v.root, v.binary, v.jobs))
    describe(base, control, r.read(v.archive))
