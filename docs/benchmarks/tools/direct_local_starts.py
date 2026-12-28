"""Audit regrouping and exact sentence probabilities at unmasked direct outputs."""
import argparse
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean

from direct_local_distribution import MODALS, evaluate, nll
from direct_local_joint import LOSSES, STAGES, PROBES, layout, load
from direct_local_onset import MEASURES, PREFIX, audit, graph, interval, summary
from direct_local_pairing import collect, read, winner

ROOT = Path(__file__).resolve().parents[1] / "direct-local-starts"
DEV = range(16364, 16370)
TEST = range(16370, 16390)
GRID = [f"starts/{g}/{w}" for g, w in product((1, 2, 4), repeat=2)]
BASE = "starts/4/1"
OUTPUT = ("full", "unseen", "held_nll", "mass", "novel")


def select(root, jobs=None):
    data = load(root / "screen", DEV, GRID, False, jobs)[256]

    def key(a):
        _, group, weight = a.split("/")
        return *summary(data, DEV, a), -int(weight), int(group)

    pick = max(GRID, key=key)
    print("choice", pick, flush=True)
    return pick


def distribution(row, factor=1.):
    """Reconstruct all valid paths from the 72 distinct initial prefixes."""
    logits = [tuple(map(float, s.split(","))) for s in row["cold_logits"].split("|")]
    assert len(logits) == 72
    assert all(len(a) == 21 and all(isfinite(q) for q in a) for a in logits)
    arm, s, d = row["arm"], int(row["seed"]), int(row["shift"])
    table, results, losses = {}, [], [[], [], []]
    for i in range(8):
        k = (arm, s, d, i)
        first = 9*i
        for modal in MODALS:
            offset = first + 1 + 2*(modal-16)
            out = logits[first], logits[offset], logits[offset+1]
            table[*k, modal] = out
            if modal != 16+(s+i) % 4:
                for a, b, values in zip(out, (modal, 8+(i+d) % 8, 20), losses, strict=True):
                    values.append(nll(a, b, factor))
        results.append(evaluate(table, k, factor))
        if "single_events" in row:
            assert winner(logits[first]) == int(row["single_events"][4*i+1], 36)
    return results, losses


def probabilities(row, scores):
    """Check independent measurements against the recorded training losses."""
    results, losses = distribution(row)
    assert sum(r[5] for r in results) == scores["pair"]
    assert sum(r[6] for r in results) == scores["single"]
    if row["arm"] != "no-write":
        for loss, name in zip(losses, LOSSES, strict=True):
            assert abs(mean(loss) - scores[name]) < 1e-5
    for i, name in enumerate(OUTPUT):
        scores[name] = mean(r[i] for r in results)


def profiles(pick):
    _, group, weight = pick.split("/")
    return list(dict.fromkeys([pick, BASE, f"starts/4/{weight}", f"starts/{group}/1"]))


def test(root, pick, jobs=None):
    plans = profiles(pick)
    cases = [(s, d, plan, arm) for s, d, plan in product(TEST, (0, 3), plans)
             for arm in (("joint", "random") if plan == pick else ("joint",))]
    tasks = [(*PREFIX, "onset", "flow", "joint", *c) for c in cases]
    path = root / "test"
    if jobs:
        collect(path, tasks, jobs)
    rows = read(path, tasks)
    signs = {s: {} for s in TEST}
    originals = {}
    stages = {n: {} for n in STAGES}
    for s, d, plan, arm in cases:
        label = plan if arm == "joint" else arm
        checks = [(label, n) for n in STAGES]
        if arm == "joint":
            checks.extend((a, 256) for a in PROBES)
        for a, n in checks:
            row = next(rows)
            assert (s, d, a, n) == (int(row["seed"]), int(row["shift"]),
                                    row["arm"], int(row["epochs"]))
            key = (a if a == label or plan == pick else plan+"-"+a, s, d)
            score = audit(row, True)
            assert key not in stages[n]
            stages[n][key] = score
            for name in LOSSES:
                score[name] = float(row[name])
                assert isfinite(score[name]) and score[name] >= 0
            edges = graph(row, signs[s], width=21, cap=.5 if n == 64 else 1.)
            if n == 64:
                initial = layout(edges)
                if arm == "joint":
                    assert originals.setdefault((s, d), (edges, score)) == (edges, score)
                else:
                    ref = originals[s, d][0]
                    assert {i: e[1:3] for i, e in edges.items()} == {i: e[1:3] for i, e in ref.items()}
            assert layout(edges) == initial
            if n == 256:
                if a == label:
                    trained = edges
                else:
                    assert edges == trained
                probabilities(row, score)
            else:
                assert row["cold_logits"] == "-"
    assert next(rows, None) is None
    return stages


def report(stages, pick):
    plans = profiles(pick)
    for n, data in stages.items():
        print(n, "single pair free given mixed perfect ties quality")
        for a in (*plans, "random", *(PROBES if n == 256 else ())):
            summary(data, TEST, a)
            fields = (*LOSSES, *OUTPUT) if n == 256 else LOSSES
            print("loss / probability", a, *(round(mean(data[a, s, d][k]
                  for s, d in product(TEST, (0, 3))), 6) for k in fields))

    def compare(ref, keys, size):
        diff = [sum(data[pick, s, d][k] - data[ref, s, d][k]
                    for d, k in product((0, 3), keys)) for s in TEST]
        wins = sum(d > 0 for d in diff)
        print(ref, keys, round(sum(diff), 4), wins, interval(diff, size))
        return sum(diff), wins

    gain, wins = compare(BASE, ["single"], 16)
    rest = [compare(BASE, [k], size)[0] >= -.02*size*len(TEST)
            for k, size in zip(MEASURES[1:4], (16, 512, 512), strict=True)]
    print("vs baseline", gain >= 32 and wins >= 14 and all(rest))
    for ref in ("random", *PROBES):
        score, wins = compare(ref, ["free", "given"], 1024)
        print("control", ref, score >= 512 and wins >= 14)
        compare(ref, ["full"], 2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--report", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    base = args.collect or args.report
    jobs = args.jobs if args.collect else None
    choice = select(base, jobs)
    report(test(base, choice, jobs), choice)
