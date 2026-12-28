"""Recompute the cost and quality of unguided neural settling before a session."""
import argparse
from itertools import product
from pathlib import Path

from direct_local_onset import PREFIX, MEASURES, SIZES, audit, graph, interval, summary
from direct_local_pairing import collect, read

ROOT = Path(__file__).resolve().parents[1] / "direct-local-rest"
DEV = range(16220, 16226)
TEST = range(16226, 16246)
STARTS = (0, 1, 2, 3, 4, 6, 9, 12, 24, 48)
ARMS = [g+"/"+a for g, a in product(("24", "mix2"),
                                    ("3/3/3/3/0/0", "3/1/3/3/0/0", "3/1/17/1/1/1"))]


def commands(seeds):
    return [(*PREFIX, "onset", "flow", "rest", s, d, arm)
            for s, d, arm in product(seeds, (0, 3), ARMS)]


def score(row, held, delay):
    corrected = dict(row)
    for k in MEASURES:
        starts = 8 if k in ("single", "pair") else 1
        corrected[k+"_ticks"] = int(row[k+"_ticks"]) - starts*delay
    return audit(corrected, held)


def load(root, seeds, jobs=None):
    tasks = commands(seeds)
    if jobs:
        collect(root, tasks, jobs)
    rows = read(root, tasks)
    signs = {s: {} for s in seeds}
    data = {}
    for s, d, arm in product(seeds, (0, 3), ARMS):
        links = None
        for delay in STARTS:
            row = next(rows)
            key = f"{arm}-{delay}", s, d
            assert key == (row["arm"], int(row["seed"]), int(row["shift"])) and key not in data
            current = graph(row, signs[s], width=21)
            assert links is None or links == current
            links = current
            data[key] = score(row, seeds == TEST, delay)
    assert next(rows, None) is None
    return data


def selection(root, jobs=None):
    data = load(root / "screen", DEV, jobs)
    scores = {}
    for arm, delay in product(ARMS, STARTS):
        name = f"{arm}-{delay}"
        values = summary(data, DEV, name)
        if delay:
            scores[name] = (*values, -delay)
    pick = max(sorted(scores), key=scores.get)
    print("choice", pick, scores[pick], flush=True)
    return pick


def confirmation(root, choice, jobs=None):
    data = load(root / "test", TEST, jobs)
    for arm, delay in product(ARMS, STARTS):
        summary(data, TEST, f"{arm}-{delay}")

    def result(s, a, k):
        return data[a, s, 0][k] + data[a, s, 3][k]
    baseline = choice.split("-")[0]+"-0"
    passes = True
    for k, size in zip(MEASURES, SIZES):
        diff = [result(s, choice, k)-result(s, baseline, k) for s in TEST]
        wins = sum(d > 0 for d in diff)
        print(choice, baseline, k, sum(diff), wins, interval(diff, size*2))
        if k == "single":
            passes &= sum(diff) >= 32 and wins >= 14
        elif k != "mixed":
            passes &= sum(diff) >= -0.02 * 40 * size
    print("criterion", passes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--report", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    base = args.collect or args.report
    jobs = args.jobs if args.collect else None
    print("arm single pair free given mixed perfect ties quality")
    pick = selection(base, jobs)
    confirmation(base, pick, jobs)
