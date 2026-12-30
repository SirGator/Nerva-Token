"""Finite-threshold test of silence at input neurons which have no incoming synapses."""

import argparse
import math
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import median

import dialog_word_delay_full as x
import dialog_word_delay_persistence as p

d, r = x.d, x.r
EPS = 1e-5
FLOORS = tuple(i / 100 for i in range(50, 100))


def floor_test(memory, bias, recurrent, gate_bias, high, low, n, levels=FLOORS):
    # Sufficient real-valued test evaluated approximately. Keep a margin
    # at every floating-point boundary. The lower trajectory uses q=0.
    if memory < 0 or recurrent > 0 or low >= -EPS or math.tanh(bias) >= -EPS:
        return None
    for level in levels:
        if high <= level + EPS:
            break
        candidate = math.tanh(memory * level + bias)
        L = min(candidate, level)
        rho = 1 - 1 / (1 + math.exp(-(recurrent * level + gate_bias)))
        predicted = L + rho**n * (high - L)
        if candidate > level + EPS or predicted > level + EPS:
            return level
    return None


def analyze(run, obs):
    s, k = run["seed"], run["arm"]
    if (s, k, run["final"]) != (obs["seed"], obs["arm"], obs["sha256"]):
        raise ValueError("unmatched endpoint")
    if "--slow-state" in run["settings"] or "--input-feedback" in run["settings"]:
        raise ValueError("uncontrolled input drive")
    pars, v = p.rows(obs)
    final = run["curve"][-1]
    rec, gain, gb = (float(final["gate_" + key]) for key in ("recurrent", "input", "bias"))
    if not all(map(math.isfinite, (rec, gain, gb))) or gain < 0 or rec > 0:
        raise ValueError("unexpected gate")
    c = Counter()
    triggered = {}
    distinct = {}
    turn = p.answers(run, obs)
    grid = x.o.grid(run, run["grid"], (0,), x.TIMES)
    if grid[0, 0] != turn[0]:
        raise ValueError("unmatched response")
    c["start"] = len(turn[0])
    c["late-start"] = len(turn[1])
    for i, (_, m, b, _, _, _) in enumerate(pars):
        first, second = v[i, 0, 0, 1], v[i, 0, 0, 2]
        # Check a second strip for *the same letter* when it arrives
        # in the second position, rather than never being activated.
        q = second + 2 * EPS
        separated = (
            p.persistent(m, b, first, v[i, 0, 0, 0])
            and q <= 0.4
            and math.tanh(m * q + b) <= q - EPS
        )
        c["order-invariant"] += separated
        for n in p.DURATIONS:
            high, low = v[i, 0, n, 1], v[i, 0, n, 2]
            if separated and (high < 0.5 or low > q):
                raise ValueError("order separation violated")
            c["order", n] += high - low >= 0.1
        for role in (1, 2):
            h, l = v[i, 0, 0, role], v[i, 0, 0, 0]
            forever = p.persistent(m, b, h, l)
            c[role, "invariant"] += forever
            for n in p.DURATIONS:
                val, base = v[i, 0, n, role], v[i, 0, n, 0]
                level = floor_test(m, b, rec, gb, h, l, n)
                key = (p.PORTS[i], role, n)
                triggered[key] = level is not None
                distinct[key] = val - base >= 0.5
                if level is not None and (val < level or base > 0):
                    raise ValueError("observed threshold violation")
                if forever and (val < 0.5 or base > 0):
                    raise ValueError("invariant threshold violation")
                c[role, n, "finite"] += triggered[key]
                c[role, n, "actual"] += distinct[key]
                c[role, n, "equal"] += val == base
                c[role, n, "new"] += triggered[key] and not forever
    words = [group[0].prompt[:2] for group in d.e.panel(s)["novel"]]
    for n in p.DURATIONS:
        for name in words:
            a, b = name
            good = name in grid[0, n]
            bound = triggered[a, 1, n] and triggered[b, 2, n]
            apart = distinct[a, 1, n] and distinct[b, 2, n]
            c[n, "names"] += good
            c[n, "bound"] += bound
            c[n, "bound-correct"] += bound and good
            c[n, "apart"] += apart
            c[n, "apart-correct"] += apart and good
    return c, [abs(v[i, 0, n, 1] - v[i, 0, n, 2]) for n in (0, 64) for i in range(6)]


def describe(source, audit):
    if len(audit["engine"]) != 64:
        raise ValueError("missing probe identity")
    results = {}
    costs = []
    for (s, k), v, o in zip(product(x.SEEDS, x.ARMS), source["runs"], audit["runs"], strict=True):
        if (s, k) != (v["seed"], v["arm"]):
            raise ValueError("wrong order")
        results[s, k] = analyze(v, o)
        costs.extend(o[key]["costs"] for key in ("pulses", "cells", "response"))
    print(
        "arm ticks [invariant finite additional actual equal] per position, names bound correct apart correct"
    )
    for k in x.ARMS:
        c = Counter()
        for s in x.SEEDS:
            c.update(results[s, k][0])
        print(
            k,
            "onset",
            c["start"],
            c["late-start"],
            "order gap 0/64",
            *(median(v for s in x.SEEDS for v in results[s, k][1][i : i + 6]) for i in (0, 6)),
        )
        print(
            k, "order invariant observed 0/64", c["order-invariant"], c["order", 0], c["order", 64]
        )
        for n in p.DURATIONS:
            parts = []
            for role in (1, 2):
                parts.append(c[role, "invariant"])
                parts.extend(c[role, n, name] for name in ("finite", "new", "actual", "equal"))
            print(
                k,
                n,
                *parts,
                *(c[n, t] for t in ("names", "bound", "bound-correct", "apart", "apart-correct")),
            )
    print(
        "seconds CPU KiB",
        sum(a["elapsed_s"] for a in costs),
        sum(a["cpu_s"] for a in costs),
        max(a["peak_rss_kib"] for a in costs),
    )
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=3)
    v = cli.parse_args()
    base = r.read(v.archive.with_name("delay-full.json.gz"))
    if v.root:
        if not v.binary or v.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(v.archive, p.probe(base, v.root, v.binary, v.jobs))
    describe(base, r.read(v.archive))
