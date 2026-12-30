"""Measure role contrasts on disjoint German instructions, without fitting a classifier."""

import argparse
import math
import struct
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from statistics import median

import dialog_word_order_paths as paths
import dialog_word_population as pop
import dialog_word_rule_combinations as l

PORTS, INTERNAL = 86, 64
SIZE = 2 * PORTS + INTERNAL
FMT = struct.Struct(f"<{SIZE}f")
COLUMNS = {
    "input": slice(PORTS),
    "core": slice(PORTS, PORTS + INTERNAL),
    "output": slice(-PORTS, None),
}
GRID = tuple(product(range(4), repeat=2))
TIMES = (8, 10, 18, 27)


def prefixes(seed):
    for cut in (4, 5, 9):
        for v, k in GRID:
            prefix = f"{l.VERBS[v]} das "
            if cut >= 5:
                prefix += l.RANKS[k]
            if cut == 9:
                prefix += " Wort. "
            yield 2 * cut, prefix, 0
    for label, _, _, _, _, q in l.contexts(seed):
        if label == "novel":
            yield 27, q.prompt, l.x.WAIT


def requests(seed):
    return "".join(f"{p.encode().hex()}\t-\t{wait}\n" for _, p, wait in prefixes(seed))


def pack(lines, seed):
    cells, ins, outs, core, _ = pop.read_graph(lines, PORTS, INTERNAL, None)
    ids = [*(ins[i] for i in range(PORTS)), *sorted(core), *(outs[i] for i in range(PORTS))]
    indices = [cells[i] for i in ids]
    data = bytearray()
    for (step, _, _), line in zip(prefixes(seed), lines, strict=True):
        clock, *row = line.split()
        if int(clock) != step or len(row) != SIZE:
            raise ValueError("misaligned population")
        data.extend(FMT.pack(*(float(row[i]) for i in indices)))
    return bytes(data)


def measure(run, root, binary):
    seed = run["seed"]
    path = root / run["arm"] / str(seed) / "model.nvt"
    if l.w.engines.digest(path) != run["final"]:
        raise ValueError("wrong endpoint")
    raw = paths.replay(
        [binary, "population", path], requests(seed), lambda lines: pack(lines, seed)
    )
    return {"arm": run["arm"], "seed": seed, "sha256": run["final"], "cells": raw}


def study(source, root, binary, jobs):
    if l.w.engines.digest(binary) != source["engine"]:
        raise ValueError("wrong execution engine")
    with ThreadPoolExecutor(jobs) as pool:
        return {
            "engine": source["engine"],
            "runs": list(pool.map(lambda v: measure(v, root, binary), source["runs"])),
        }


def contrasts(z):
    """Match NERVA.Dynamics.RulePatterns.common and other on one row-major grid."""
    if len(z) != 16 or not all(map(math.isfinite, z)):
        raise ValueError("expected a complete finite 4x4 grid")

    def half(j):
        return (
            math.fsum(
                sign * z[4 * v + (v + j + bit) % 4]
                for v in range(4)
                for bit, sign in ((0, 1), (1, -1))
            )
            / 8
        )

    return half(0), half(2)


def agreement(vectors):
    """Concatenate each population across contexts. Never average signs across words."""
    a, b = zip(*vectors, strict=True)
    e = math.fsum(x * x for x in a)
    f = math.fsum(x * x for x in b)
    dot = math.fsum(x * y for x, y in zip(a, b, strict=True))
    rho = 2 * dot / (e + f) if e + f else 0.0
    return rho, math.sqrt(e / len(a)), math.sqrt(f / len(a))


def check(v, a, code):
    seed = v["seed"]
    if (seed, v["arm"], v["final"]) != (a["seed"], a["arm"], a["sha256"]):
        raise ValueError("wrong graph")
    if (
        len(code.vocab) != PORTS
        or int(v["curve"][-1]["neurons"]) != SIZE
        or int(v["settings"][5]) != 2
    ):
        raise ValueError("unexpected population size or time base")
    raw = paths.unpack(a["cells"], FMT, requests(seed))
    groups = {t: [] for t in TIMES}
    for (tick, text, wait), z in zip(prefixes(seed), raw, strict=True):
        if tick != 2 * len(code.encode(text)) + wait or not all(map(math.isfinite, z)):
            raise ValueError("clock or cell value")
        groups[tick].append(z)
    if any(len(g) != (192 if t == 27 else 16) for t, g in groups.items()):
        raise ValueError("incomplete population")
    if any(row != groups[8][i - i % 4] for i, row in enumerate(groups[8])):
        raise ValueError("different results before the position word")
    novel = [
        ids[0]
        for (label, *_), ids in zip(l.contexts(seed), v["observations"][-1]["ids"], strict=True)
        if label == "novel"
    ]
    for row, token in zip(groups[27], novel, strict=True):
        scores = row[COLUMNS["output"]]
        if max(range(PORTS), key=lambda j: (scores[j], j)) != token:
            raise ValueError("population disagrees with free generation")
    return groups


def analyze(groups):
    by = {}
    for time, rows in groups.items():
        by_time = [
            [contrasts(z) for z in zip(*rows[j : j + 16], strict=True)]
            for j in range(0, len(rows), 16)
        ]
        for group, cols in COLUMNS.items():
            by[time, group] = agreement([v for ctx in by_time for v in ctx[cols]])
    return by


def verify(source, audit):
    if source["engine"] != audit["engine"]:
        raise ValueError("unmatched engine")
    scores = l.verify(source)
    result = {}
    for v, a in zip(source["runs"], audit["runs"], strict=True):
        seed, name = v["seed"], v["arm"]
        code, _ = l.vocabulary(l.batches(seed, l.ARMS[name][1], 16))
        study = check(v, a, code)
        by = analyze(study)
        result[seed, name] = (by, scores[seed, name, len(v["observations"])]["novel", "all"])
    return result


def describe(source, audit):
    by = verify(source, audit)
    print("arm seed full/12 | core agreement at 8 10 18 27 | RMS common and other at 18")
    for (seed, name), (g, n) in by.items():
        print(
            name,
            seed,
            n,
            *(f"{val:.5g}" for val in [*(g[t, "core"][0] for t in TIMES), *g[18, "core"][1:]]),
        )
    print("medians arm full/48 time | input core output [agreement, common RMS, other RMS]")
    for name in l.ARMS:
        sel = [by[seed, name] for seed in l.SEEDS]
        for t in TIMES:
            print(
                name,
                sum(n for _, n in sel),
                t,
                *(
                    f"{median(g[t, group][i] for g, _ in sel):.5g}"
                    for group in COLUMNS
                    for i in range(3)
                ),
            )
    costs = [v["cells"]["costs"] for v in audit["runs"]]
    print(
        "elapsed_s cpu_s peak_rss_kib",
        sum(c["elapsed_s"] for c in costs),
        sum(c["cpu_s"] for c in costs),
        max(c["peak_rss_kib"] for c in costs),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--source", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=2)
    args = cli.parse_args()
    base = l.r.read(args.source or args.archive.with_name("rule-combinations.json.gz"))
    if args.root:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        l.r.write(args.archive, study(base, args.root, args.binary, args.jobs))
    describe(base, l.r.read(args.archive))
