"""Reconstruct the controlled crossing of birth history and local weights."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path

from direct_local_boundary import interval
from direct_local_complementary import PREFIX, graph, inspect, schedule
from direct_local_context import summary
from direct_local_pairing import collect, read

ROOT = Path(__file__).resolve().parents[1] / "direct-local-imprint"
TEST = range(16092, 16112)
CASES = list(product(TEST, (0, 1)))
COMMANDS = [(*PREFIX, "context", "imprint", s, d) for s, d in CASES]
ARMS = ("FF", "RR", "FR", "RF", "random-F", "random-R")


def births(trace, links):
    """Match the actual slots of each output to its ordered birth signs."""
    assert len(trace) == 160 and set(trace) <= set("EI-")
    expected = {}
    for j in range(5):
        signs = trace[j::5].replace("-", "")
        assert len(signs) <= 16
        for i, p in enumerate(signs):
            expected[16*j+i] = p
    assert {k: v[2] for k, v in links.items()} == expected


def load(rows):
    results, signs = {}, {s: {} for s in TEST}
    counts = {a: Counter() for a in ARMS}
    for seed, shift in CASES:
        order = schedule(seed)
        contacts, times = {}, {}
        for arm in ARMS:
            row = next(rows)
            key = arm, seed, shift
            assert key == (row["arm"], int(row["seed"]), int(row["shift"]))
            results[key] = inspect(row, order)
            edges = graph(row, signs[seed])
            births(row["births"], edges)
            contacts[arm] = {k: v[:3] for k, v in edges.items()}
            times[arm] = row["births"]
            for _, _, p, w in edges.values():
                counts[arm][p] += 1
                counts[arm][p+"+"] += int(w > 0)
        for a, b in (("FF", "FR"), ("RR", "RF"), ("random-F", "random-R")):
            assert times[a] == times[b] and contacts[a] == contacts[b]
        assert times["random-F"] == times["FF"]
    assert next(rows, None) is None
    return results, counts


def report(rows):
    stats, counts = load(rows)
    print("arm perfect correct 0 1 2 4 early opposite end other ties quality")
    for a in ARMS:
        summary(stats, TEST, a)
        print(a, dict(counts[a]))

    def effect(label, terms):
        contrasts = [
            sum(c * stats[a, s, d]["correct"] for a, c in terms.items() for d in (0, 1))
            for s in TEST
        ]
        wins = sum(d > 0 for d in contrasts)
        print(label, sum(contrasts), wins, interval(contrasts), sum(contrasts) >= 512 and wins >= 14)
        return sum(contrasts)

    sources = effect("sources", dict(FF=0.5, RF=-0.5, FR=0.5, RR=-0.5))
    weights = effect("weights", dict(FF=0.5, FR=-0.5, RF=0.5, RR=-0.5))
    effect("interaction", dict(FF=1, RF=-1, FR=-1, RR=1))
    gain = effect("total", dict(FF=1, RR=-1))
    assert sources + weights == gain
    for a, b in (("FF", "RF"), ("FR", "RR"), ("FF", "FR"), ("RF", "RR"),
                 ("FF", "random-F"), ("FR", "random-R")):
        effect(a+" vs "+b, {a: 1, b: -1})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--report", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.collect:
        collect(args.collect, COMMANDS, args.jobs)
    report(read(args.collect or args.report, COMMANDS))
