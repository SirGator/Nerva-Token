"""Reconstruct local development and subsequent training on the same direct graph."""
import argparse
from itertools import product
from math import isfinite, log
from pathlib import Path
from statistics import mean

from direct_local_onset import MEASURES, PREFIX, SIZES, audit, graph, interval, summary
from direct_local_pairing import collect, read

ROOT = Path(__file__).resolve().parents[1] / "direct-local-joint"
DEV = range(16338, 16344)
TEST = range(16344, 16364)
GRID = [f"{p}/{a}/{g}" for p, a, g in product(("steep", "uniform"), (1, 4), ("4", "mix2"))]
ARMS = ("joint", "local", "structure", "random")
PROBES = ("no-write", "block-e", "block-i")
LOSSES = ("modal_nll", "verb_nll", "end_nll")
STAGES = (64, 192, 256)


def layout(contacts):
    return {i: edge[:3] for i, edge in contacts.items()}


def load(path, seeds, profiles, test, jobs=None):
    cases = list(product(seeds, (0, 3), profiles, ARMS if test else ("joint",)))
    tasks = [(*PREFIX, "onset", "flow", "joint", *c) for c in cases]
    if jobs:
        collect(path, tasks, jobs)
    rows = read(path, tasks)
    signs = {s: {} for s in seeds}
    data = {n: {} for n in STAGES}
    for seed, shift, plan, arm in cases:
        label = plan if arm == "joint" else arm
        sequence = [(label, n) for n in STAGES]
        if test and arm == "joint":
            sequence.extend((probe, 256) for probe in PROBES)
        for name, n in sequence:
            row = next(rows)
            key = name, seed, shift
            assert key == (row["arm"], int(row["seed"]), int(row["shift"]))
            assert key not in data[n] and int(row["epochs"]) == n
            edges = graph(row, signs[seed], width=21, cap=.5 if n == 64 or arm == "local" else 1.)
            score = audit(row, test)
            for k in LOSSES:
                score[k] = float(row[k])
                assert isfinite(score[k]) and score[k] >= 0
            data[n][key] = score
            if test and n == 256 and arm == "joint":
                if name == plan:
                    reference = row
                elif name == "no-write":
                    for k in MEASURES:
                        score[k, "changes"] = sum(x != y for x, y in zip(
                            row[k + "_events"], reference[k + "_events"], strict=True))
            if name in PROBES:
                assert edges == trained
                if name == "no-write":
                    assert all(score[k] == data[n][plan, seed, shift][k] for k in LOSSES)
            elif n == 64:
                initial = layout(edges)
                if arm == "joint":
                    chosen = edges
                elif arm == "structure":
                    assert initial == layout(chosen) and all(e[-1] == 0 for e in edges.values())
                    assert all(abs(score[k] - log(21)) < 1e-6 for k in LOSSES)
                elif arm == "local":
                    assert chosen == edges and score == data[64][plan, seed, shift]
                elif arm == "random":
                    assert {i: e[1:3] for i, e in edges.items()} == {
                        i: e[1:3] for i, e in chosen.items()}
            elif arm != "local":
                assert layout(edges) == initial
                if n == 256:
                    trained = edges
    assert next(rows, None) is None
    return data


def select(root, jobs=None):
    dev = load(root / "screen", DEV, GRID, False, jobs)
    scores = {a: summary(dev[256], DEV, a) for a in GRID}
    chosen = max(sorted(GRID), key=scores.get)
    print("choice", chosen, scores[chosen], flush=True)
    return chosen


def confirm(root, chosen, jobs=None):
    stages = load(root / "test", TEST, [chosen], True, jobs)
    for n, data in stages.items():
        print(n, "single pair free given mixed perfect ties quality")
        arms = [chosen, *ARMS[1:]]
        if n == 256:
            arms.extend(PROBES)
        results = {a: summary(data, TEST, a) for a in arms}
        for a in arms:
            print("train nll", a, *(round(mean(data[a, s, d][k]
                  for s, d in product(TEST, (0, 3))), 6) for k in LOSSES))

    def gain(ref, metrics):
        def count(s, a):
            return sum(data[a, s, d][k] * (256 // n)
                       for k, n in zip(MEASURES, SIZES) if k in metrics for d in (0, 3))
        diff = [count(s, chosen) - count(s, ref) for s in TEST]
        wins = sum(d > 0 for d in diff)
        print(ref, metrics, sum(diff), wins, interval(diff, len(metrics) * 512))
        return sum(diff), wins

    threshold = len(TEST) * 512
    weakest = results[chosen][0] - results["local"][0]
    _, wins = gain("local", MEASURES[:4])
    changes = [gain("local", [k])[0] for k in MEASURES[:4]]
    print("vs local", weakest >= 0.1 * threshold and wins >= 14 and min(changes) >= -.02 * threshold)
    for ref in ("random", "structure", *PROBES):
        delta, wins = gain(ref, ["free", "given"])
        if ref not in ("structure", "no-write"):
            print("control", ref, delta >= 512 and wins >= 14)
    for a in arms:
        for name in MEASURES[:4]:
            print(a, name, "modal early verb early end", *(sum(
                data[a, s, d][name, k] for s, d in product(TEST, (0, 3)))
                for k in ("modal", "early_first", "verb", "early_second", "end")))
    print("changed words without writing", *(sum(
        data["no-write", s, d][k, "changes"] for s, d in product(TEST, (0, 3))) for k in MEASURES))
    return stages


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--report", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    base = args.collect or args.report
    jobs = args.jobs if args.collect else None
    confirm(base, select(base, jobs), jobs)
