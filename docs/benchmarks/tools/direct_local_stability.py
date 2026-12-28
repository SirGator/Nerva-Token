"""Recompute the available mixed signal before choosing a common graph profile."""
from collections import defaultdict
import argparse
from itertools import product
from math import isfinite, isclose
from statistics import median
from pathlib import Path

from direct_local_continuity import (TEST as PRIOR, ROOT as ARCHIVE, ARMS, verify, metric, report)
from direct_local_switch import PREFIX
from direct_local_pairing import collect, read

ROOT = Path(__file__).resolve().parents[1] / "direct-local-stability"
DEV, TEST = range(15862, 15868), range(15868, 15888)
OLD = "7/7/17/6/7"
CMD = (*PREFIX, "stability")
FIELDS = "m0 m1 h sat0 sat1 sd0 sd1".split()


def screen(path):
    out = {}
    for r in read(path, [(*CMD, "screen", s) for s in DEV]):
        key = r["profile"], int(r["seed"])
        assert key not in out
        out[key] = tuple(float(r[k]) for k in FIELDS)
        assert all(isfinite(x) and 0 <= x <= 2 for x in out[key])
    grid = [f"{a}/{e}/{i}/{t}/{e}" for a, e, i, t in
            product((7, 12, 17), range(1, 8), (7, 12, 17), (4, 5, 6, 8))]
    assert set(out) == set(product(grid, DEV))

    def rank(p):
        a, e, i, t, _ = map(int, p.split("/"))
        m = [min(out[p, s][:2]) for s in DEV]
        return (median(x*x/(x + out[p, s][2] + 1e-6) for x, s in zip(m, DEV)),
                median(m), -t, -e, -i, -a)

    choice = max(grid, key=rank)
    print("choice", choice, "score", rank(choice)[:2], "old", rank(OLD)[:2], flush=True)
    return choice, out


def variants(choice):
    return list(dict.fromkeys([choice, choice.rsplit("/", 1)[0]+"/1", OLD, "7/7/17/6/1"]))


def commands(seeds, profiles):
    return [(*CMD, "train", s, d, p, "controls" if p == profiles[0] else "single")
            for s, d, p in product(seeds, (0, 1), profiles)]


def checks(choice):
    return [(*CMD, "check", s, p) for s, p in product(DEV, dict.fromkeys((choice, OLD)))]


def signals(group):
    import numpy as np
    # Compute independently of the Rust reducer, using double precision.
    assert set(group) == set(product(range(5), range(4)))
    x = np.array([group[i, j] for i, j in product(range(5), range(4))], dtype=np.float32)
    assert x.shape == (20, 246) and np.isfinite(x).all() and (abs(x) <= 1.).all()
    x = x.reshape(5, 4, 246)
    u = x.astype(float) / (1 + np.exp(2 - 16*x.astype(float)))

    def rms(a):
        return float(np.sqrt(np.mean(a*a)))

    def mixed(a):
        return rms((a[0]-a[1]-a[2]+a[3])/4)

    return (mixed(u[4]), mixed(u[:4].mean(axis=0)), rms(u[:4]-u[4]),
            float((abs(x[4]) > .95).mean()), float((abs(x[:4]) > .95).mean()),
            rms(u[4].std(axis=0)), rms(u[:4].std(axis=1)))


def unpack(rows):
    groups, stats, choices = {}, {}, defaultdict(list)
    for r in rows:
        p = r.pop("profile")
        if r["arm"] not in ("before", "after"):
            choices[p].append(r)
            continue
        period = int(p.split("/")[3])
        k = p, r["arm"], int(r["seed"]), int(r["shift"])
        i, j = int(r["first"]), int(r["second"])
        assert r["generated"] == "-" and int(r["ticks"]) == period * (2 if i == 4 else 6)
        assert k not in stats and (i, j) not in groups.setdefault(k, {})
        groups[k][i, j] = r["logits"].split(",")
        if len(groups[k]) == 20:
            stats[k] = signals(groups.pop(k))
    assert not groups
    return stats, choices


def check_selection(rows, choice, table):
    stats, choices = unpack(rows)
    assert not choices
    assert set(stats) == set(product((choice, OLD), ("before",), DEV, (0,)))
    for (p, _, s, _), vals in stats.items():
        assert all(isclose(a, b, abs_tol=1.e-7) for a, b in zip(vals, table[p, s], strict=True))


def audit(rows, seeds, profiles):
    stats, choices = unpack(rows)
    phases = "before", "after"
    assert set(stats) == set(product(profiles, phases, seeds, (0, 1)))
    assert set(choices) == set(profiles)
    print("median", *FIELDS)
    for p, phase in product(profiles, phases):
        vals = [stats[p, phase, s, d] for s, d in product(seeds, (0, 1))]
        print(p, phase, *(round(median(v), 7) for v in zip(*vals)))
    scores = {}
    for p in profiles:
        arms = ARMS if p == profiles[0] else ("stream", "reset")
        data = verify(choices[p], seeds, arms, period=int(p.split("/")[3]))
        print("profile", p)
        if p == profiles[0]:
            report(data, seeds)
        else:
            metric(data, seeds, "reset")
        scores[p] = metric(data, seeds, "stream")
    return scores, choices


def contrast(scores, p, q):
    gain = scores[p][1] - scores[q][1]
    wins = sum(scores[p][2][s] > scores[q][2][s] for s in TEST)
    print(p, "vs", q, "gain", gain, "wins", wins, gain >= 64 and wins >= 14)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--report", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    base = args.collect or args.report
    if args.collect:
        collect(base / "screen", [(*CMD, "screen", s) for s in DEV], args.jobs)
    best, table = screen(base / "screen")
    profiles = variants(best)
    if args.collect:
        collect(base / "check", checks(best), args.jobs)
        collect(base / "replay", commands(PRIOR, [OLD]), args.jobs)
        collect(base / "test", commands(TEST, profiles), args.jobs)
    check_selection(read(base / "check", checks(best)), best, table)
    _, original = audit(read(base / "replay", commands(PRIOR, [OLD])), PRIOR, [OLD])
    previous = read(ARCHIVE, [(*PREFIX, "continuity", s, d) for s, d in product(PRIOR, (0, 1))])
    assert original[OLD] == list(previous)
    scores, _ = audit(read(base / "test", commands(TEST, profiles)), TEST, profiles)
    contrast(scores, best, OLD)
    for p in dict.fromkeys((best, OLD)):
        weak = p.rsplit("/", 1)[0]+"/1"
        if p != weak:
            contrast(scores, weak, p)


if __name__ == "__main__":
    main()
