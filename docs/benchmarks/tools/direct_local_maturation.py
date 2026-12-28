"""Audit how many active afferents survive the local maturation schedule."""
import argparse
from itertools import product
from pathlib import Path
from statistics import mean

from direct_local_pairing import collect, read
from direct_local_release import quality
from direct_local_switch import ARMS, PREFIX, report, summarize, verify

ROOT = Path(__file__).resolve().parents[1] / "direct-local-maturation"
TEST = range(15822, 15842)
INTERVALS = 4, 16, 32, 48
STOPS = 256, 512, 1024
TIMES = [f"{i}/{n}" for i, n in product(INTERVALS, STOPS)]


def connections(detail, arm, r):
    every, epoch = map(int, arm.split("/"))
    rows = []
    counts = [0] * 4
    for incoming in detail.split("|"):
        weights = {}
        for edge in incoming.split(",") if incoming else []:
            src, w = edge.split(":")
            i, weight = int(src), float(w)
            assert i not in weights and 10 <= i < 256 and 0 <= weight <= .5
            weights[i] = weight
            sign = i % 5 == 4
            counts[sign] += 1
            counts[sign + 2] += weight > 0
        assert len(weights) <= min(16, 1 + (epoch-1) // every)
        rows.append(weights)
    assert len(rows) == 5
    assert counts == [int(r[k]) for k in ("e", "i", "live_e", "live_i")]
    return rows


def unpack(rows, snapshots):
    for r in rows:
        arm = r["arm"]
        detail = r.pop("detail")
        if arm in TIMES:
            key = arm, int(r["seed"]), int(r["shift"])
            edges = connections(detail, arm, r)
            assert snapshots.setdefault(key, edges) == edges
            detail = ""
        yield {**r, "cycle": detail}


def trajectory(data, snapshots):
    for seed, d, i, m in product(TEST, (0, 1), (0, 1), (2, 3)):
        assert data["local", seed, d, i, m] == data["32/1024", seed, d, i, m]
    for s, d, n in product(TEST, (0, 1), INTERVALS):
        for t, u in zip(STOPS, STOPS[1:]):
            early, late = (snapshots[f"{n}/{epoch}", s, d] for epoch in (t, u))
            for x, y in zip(early, late):
                assert tuple(x) == tuple(y)[:len(x)]
    for arm in TIMES:
        summarize(data, TEST, arm)
        counts, common, dead = [], [], []
        for s, d in product(TEST, (0, 1)):
            graph = snapshots[arm, s, d]
            active = [{k for k, v in row.items() if v > 0} for row in graph]
            counts.append(sum(map(len, active)))
            common.append(len(active[0] & active[1]))
            dead.append(sum(map(len, graph)) - counts[-1])
        print("mean active / shared by colors / zero", mean(counts), mean(common), mean(dead))
    a, b = [quality(data, TEST, arm)[0] for arm in ("local", "4/1024")]
    gain, extra = a[0]-b[0], a[2]-b[2]
    print("gain in graphs / endings", gain, extra, "criterion", gain >= 4 and extra >= 8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--report", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    base = args.collect or args.report
    commands = [(*PREFIX, "maturation", s, d, n)
                for s, d, n in product(TEST, (0, 1), INTERVALS)]
    if args.collect:
        collect(base, commands, args.jobs)
    snapshots = {}
    data = verify(unpack(read(base, commands), snapshots), TEST, [*ARMS, *TIMES])
    report(data, TEST)
    trajectory(data, snapshots)


if __name__ == "__main__":
    main()
