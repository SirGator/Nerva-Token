"""Measure trace growth and require ongoing writes before selecting a setting."""
import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean

from direct_local_continuity import target
from direct_local_pairing import collect, read
from direct_local_series import (PREFIX, TEST as PREVIOUS, ROOT as ARCHIVE,
                                 audit, vector, summary)

ROOT = Path(__file__).resolve().parents[1] / "direct-local-traces"
DEV = range(15908, 15914)
TEST = range(15914, 15934)
GRID = [f"{s}/{m}/{a}" for s, m, a in product((.65, .13, .026), (9, 0, -4, -12), (8, -8))]
REF = GRID[0]
GROUPS = "input", "feedback", "core-E", "core-I", "new-E", "new-I"
SNAPS = 1, 4, 16, 64, 256, 512, 1024, 2048


def trace_rows(text, clear):
    rows = []
    for group in text.split("|"):
        n, mass, peak, large, clipped, events = group.split(",")
        n, mass, peak = int(n), float(mass), float(peak)
        large, clipped, events = map(int, (large, clipped, events))
        assert 0 <= clipped <= large <= n and events >= 0
        assert .9 * clipped + .01 * (large-clipped) <= mass + 1e-6*n
        assert 0 <= peak <= .9 and peak <= mass+1e-6 <= (peak+1e-6)*n+1.1e-6
        if clear:
            assert peak == mass == large == clipped == 0
        rows.append((n, mass, peak, large, clipped, events))
    assert len(rows) == 6 and rows[0][0] == rows[1][0] == 80
    assert sum(r[0] for r in rows[-2:]) <= 80
    return rows


def margin(z, y):
    return z[y] - max(x for i, x in enumerate(z) if i != y)


def evaluate(rows, seeds, arms, length=256):
    snapshots, columns, margins = {}, {}, defaultdict(list)

    def decode():
        for r in rows:
            arm = r["arm"], 0, int(r["clear"])
            s, d, k, step = (int(r[i]) for i in ("seed", "shift", "case", "index"))
            key = arm, s, d
            assert bool(r["traces"]) == (step+1 in SNAPS)
            if r["traces"]:
                stats = trace_rows(r["traces"], arm[2])
                counts = [g[0] for g in stats]
                assert columns.setdefault((s, d), counts) == counts
                snapshots[key, step+1] = stats
            y = target(k, d)[0]
            m0 = margin(vector(r["logits"]), y)
            m1 = margin(vector(r["conditional"] or r["after"]), 4)
            margins[key].append(min(m0, m1))
            yield r

    runs = audit(decode(), seeds, arms, length)
    result = {}
    for arm in arms:
        keys = list(product((arm,), seeds, (0, 1)))
        ok = {k:sum(r[0] for r in runs[k]) for k in keys}
        solved = sum(ok[arm, s, 0] == ok[arm, s, 1] == length for s in seeds)
        active = 0
        for k in keys:
            v = snapshots.get((k, 256))
            if v and sum(g[3] for g in v) and sum(g[5] for g in v):
                active += 1
        tail = sum(sum(r[0] for r in runs[k][length-64:]) for k in keys)
        worst = mean(min(margins[k]) for k in keys)
        result[arm] = solved, tail, sum(ok.values()), worst, active
    return runs, result, snapshots


def commands(phase, seeds, *args):
    return [(*PREFIX, "traces", phase, s, d, *args) for s, d in product(seeds, (0, 1))]


def select(path):
    arms = [(a, 0, 0) for a in GRID]
    _, scores, _ = evaluate(read(path, commands("development", DEV)), DEV, arms)
    eligible = []
    print("setting graphs tail correct mean-worst-margin active")
    for (a, _, _), (full, tail, correct, worst, active) in scores.items():
        print(a, full, tail, correct, round(worst, 6), active)
        if active == len(DEV)*2:
            eligible.append(a)
    assert eligible
    best = max(eligible, key=lambda a: (*scores[a, 0, 0][:4], *map(float, a.split("/"))))
    print("choice", best, flush=True)
    return best


def progression(groups, arm, seeds, length=256):
    print("activity", arm[0], "step/group/count/mean-abs/fraction-strong/fraction-clipped/max/attempts-before-clipping")
    for step in (n for n in SNAPS if n <= length):
        blocks = [groups[((arm, s, d), step)] for s, d in product(seeds, (0, 1))
                  if ((arm, s, d), step) in groups]
        if not blocks:
            continue
        for group, values in zip(GROUPS, zip(*blocks)):
            n, mass, peak, large, clipped, events = zip(*values)
            total = sum(n)
            print(step, group, total, round(sum(mass)/max(1, total), 7),
                  round(sum(large)/max(1, total), 6), round(sum(clipped)/max(1, total), 6),
                  max(peak), sum(events))


def variants(best):
    alpha, rest = best.split("/", maxsplit=1)
    return list(dict.fromkeys([(p, 0, 0) for p in (best, REF, f"{alpha}/9/8", f"0.65/{rest}")])) + [
        (best, 0, 1)]


def replay(path):
    previous = read(ARCHIVE, [(*PREFIX, "series", s, d) for s, d in product(PREVIOUS, (0, 1))])
    expected = (r for r in previous if r["arm"] == "local" and r["gap"] == r["clear"] == "0")

    def verify():
        for r, old in zip(read(path, commands("replay", PREVIOUS)), expected, strict=True):
            assert {k: v for k, v in r.items() if k != "traces"} == dict(old, arm=REF)
            yield r

    arm = REF, 0, 0
    _, scores, snaps = evaluate(verify(), PREVIOUS, [arm])
    print("matched previous series", scores)
    progression(snaps, arm, PREVIOUS)


def report(base, best):
    arms = variants(best)
    runs, scores, snaps = evaluate(read(base / "test", commands("test", TEST, best)), TEST, arms)
    print("graphs total color stop probability observed tied quartiles")
    short = {a: summary(runs, TEST, a) for a in arms}
    first = best, 0, 0
    progression(snaps, first, TEST)
    wins = sum(short[first][1][s] > short[REF, 0, 0][1][s] for s in TEST)
    active = scores[first][-1]
    print("active", active, "wins", wins, "short", short[first][0] >= 16 and active == 40 and wins >= 14)
    def verify_prefix():
        # Include every logit and tick, even when both branches choose the same word.
        expected = (row for row in read(base / "test", commands("test", TEST, best))
                    if row["arm"] == best and row["clear"] == "0")
        for r in read(base / "long", commands("long", TEST, best)):
            if int(r["index"]) < 256:
                assert r == next(expected, None), "differing start of long run"
            yield r
        assert next(expected, None) is None

    long, _, later = evaluate(verify_prefix(), TEST, [first], 2048)
    for k in long:
        assert runs[k] == long[k][:256]
    for k in snaps:
        if k[0][0] == first:
            assert snaps[k] == later[k]
    result = summary(long, TEST, first, 2048)
    print("long", result[0] >= 16)
    progression(later, first, TEST, 2048)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--report", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    base = args.collect or args.report
    if args.collect:
        for mode, seeds in (("replay", PREVIOUS), ("development", DEV)):
            collect(base / mode, commands(mode, seeds), args.jobs)
    replay(base / "replay")
    best = select(base / "development")
    if args.collect:
        for mode in ("test", "long"):
            collect(base / mode, commands(mode, TEST, best), args.jobs)
    report(base, best)


if __name__ == "__main__":
    main()
