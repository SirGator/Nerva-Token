"""Audit heterogeneous self-coupling and matched direct neural controls."""
import argparse
from itertools import product
from pathlib import Path
from statistics import mean

from direct_local_onset import (CONTROLS, MEASURES, PREFIX, SIZES, SWAPS, audit, graph,
                                interventions, interval, summary)
from direct_local_pairing import collect, read

ROOT = Path(__file__).resolve().parents[1] / "direct-local-timescales"
TEST = range(16292, 16312)
ARMS = [f"{t}/{p}/{g}" for t, p, g in product(
    (3, 4), ("steep", "uniform"), ("flat", "e", "i", "both"))]
PRIMARY = "4/steep/both"
BASE = "4/steep/flat"
REDRAW = [f"redraw-{k}" for k in range(1, 5)]
EXTRA = ["random", *CONTROLS, *REDRAW]
CASES = list(product(TEST, (0, 3), ARMS))
TASKS = [(*PREFIX, "onset", "flow", "timescales", *case) for case in CASES]


def report(path):
    data = {}
    signs = {s: {} for s in TEST}
    logs = read(path, TASKS)
    for s, d, arm in CASES:
        links = {}
        for label in ([arm, *EXTRA] if arm == PRIMARY else [arm]):
            row = next(logs)
            key = label, s, d
            assert key == (row["arm"], int(row["seed"]), int(row["shift"])) and key not in data
            links[label] = graph(row, signs[s], width=21)
            data[key] = audit(row, True, int(arm.split("/")[0]))
        if arm == PRIMARY:
            assert all(links[k] == links[arm] for k in ("no-write", *REDRAW))
            assert {k: v[2] for k, v in links[arm].items()} == {
                k: v[2] for k, v in links["random"].items()}
            interventions(links, arm)
    assert next(logs, None) is None
    print("arm single pair free given mixed perfect ties quality")
    results = {a: summary(data, TEST, a) for a in [*ARMS, *EXTRA]}

    def pair(s, a, key):
        return data[a, s, 0][key] + data[a, s, 3][key]

    diff = [sum((pair(s, PRIMARY, k) - pair(s, BASE, k))*(256//n)
                for k, n in zip(MEASURES[:4], SIZES)) for s in TEST]
    wins = sum(d > 0 for d in diff)
    differences = [sum(pair(s, PRIMARY, k) - pair(s, BASE, k) for s in TEST)/(40*n)
                   for k, n in zip(MEASURES[:4], SIZES)]
    gain = (results[PRIMARY][0] - results[BASE][0]) / (40 * 256)
    print("minimum gain", gain, "mean change", interval(diff, 2048), wins,
          "individual", differences, gain >= 0.1 and wins >= 14 and min(differences) >= -0.02)

    def series(s, a):
        return pair(s, a, "free") + pair(s, a, "given")

    for refs in (["random"], SWAPS, REDRAW, ["no-write"]):
        effect = [series(s, PRIMARY) - mean(series(s, a) for a in refs) for s in TEST]
        wins = sum(d > 0 for d in effect)
        print("control", refs[0], sum(effect), interval(effect, 1024), wins,
              sum(effect) >= 512 and wins >= 14)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--report", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, default=7)
    args = parser.parse_args()
    if args.collect:
        collect(args.collect, TASKS, args.jobs)
    report(args.collect or args.report)
