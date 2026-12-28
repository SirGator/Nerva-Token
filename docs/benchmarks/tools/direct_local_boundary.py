"""Audit complementary interventions on training state at sentence boundaries."""
import argparse
from collections import Counter
from itertools import product, zip_longest
from pathlib import Path
from random import Random

from direct_local_complementary import PREFIX, GAPS, graph, inspect, schedule
from direct_local_context import summary
from direct_local_pairing import collect, read

ROOT = Path(__file__).resolve().parents[1] / "direct-local-boundary"
TEST = range(16052, 16072)
ARMS = ("full", "activity", "trace", "reset", "erase")
CASES = list(product(TEST, (0, 1), ARMS))
COMMANDS = [(*PREFIX, "context", "boundary", s, d, arm) for s, d, arm in CASES]


def load(rows):
    results, links, decisions = {}, {}, {}
    signs = {s: {} for s in TEST}
    for seed, shift, arm in CASES:
        order = schedule(seed)
        for label in (arm, arm + "-clear"):
            row = next(rows)
            key = (label, seed, shift)
            assert key == (row["arm"], int(row["seed"]), int(row["shift"]))
            results[key] = inspect(row, order)
            links[key] = graph(row, signs[seed])
            decisions[key] = row["choices"]
        assert links[arm, seed, shift] == links[arm + "-clear", seed, shift]
    assert next(rows, None) is None
    return results, links, decisions


def interval(differences, per_graph=512):
    """Descriptive 95% percentile bootstrap of intact graph pairs."""
    rng = Random(16052)
    n = len(differences)
    scale = 100 / (n * per_graph)
    draws = sorted(sum(rng.choices(differences, k=n)) for _ in range(10000))
    return tuple(round(x * scale, 3) for x in (sum(differences), draws[249], draws[9749]))


def report(rows):
    results, links, decisions = load(rows)

    def gain(arm, reference):
        return [sum(results[arm, s, d]["correct"] - results[reference, s, d]["correct"]
                    for d in (0, 1)) for s in TEST]

    def compare(arm, reference):
        change = gain(arm, reference)
        wins = sum(d > 0 for d in change)
        words, different = 0, Counter()
        for s, d in product(TEST, range(2)):
            left, right = (decisions[k, s, d] for k in (arm, reference))
            words += sum(a != b for a, b in zip_longest(left, right))
            for sign in ("E", "I"):
                def selected(k):
                    return {(i, j) for i, j, p, _ in links[k, s, d].values() if p == sign}
                a, b = selected(arm), selected(reference)
                different[sign, "both"] += len(a & b)
                different[sign, "union"] += len(a | b)
        print(arm, "vs", reference, sum(change), wins, interval(change), "words", words,
              "E/I intersection and union", *(different[p, what]
              for p, what in product("EI", ("both", "union"))))
        return sum(change), wins

    print("arm perfect correct", *GAPS, "early opposite end other ties quality")
    for a in ARMS:
        summary(results, TEST, a)
        summary(results, TEST, a + "-clear")
        compare(a, a + "-clear")
        for sign in "EI":
            born = Counter()
            live = Counter()
            for s, d in product(TEST, range(2)):
                for _, receiver, polarity, weight in links[a, s, d].values():
                    if polarity == sign:
                        born[receiver] += 1
                        live[receiver] += int(weight > 0)
            print(a, sign, "born active", sum(born.values()), sum(live.values()),
                  "active by output", *(live[j] for j in range(5, 10)))
    total, wins = compare("full", "reset")
    activity, wins_a = compare("activity", "reset")
    trace, _ = compare("trace", "reset")
    compare("full", "activity")
    compare("full", "erase")
    interaction = [x - y for x, y in zip(gain("full", "trace"), gain("activity", "reset"))]
    print("interaction", sum(interaction), interval(interaction))
    print("criterion", min(total, activity) >= 512 and min(wins, wins_a) >= 14
          and total - activity <= 204 and 2 * trace < total)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--report", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.collect:
        collect(args.collect, COMMANDS, args.jobs)
    report(read(args.collect or args.report, COMMANDS))
