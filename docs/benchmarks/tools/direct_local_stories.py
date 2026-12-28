"""Audit 21-way free decisions, external prompts, timing and contact changes."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import mean

from direct_local_boundary import interval
from direct_local_complementary import SWAPS, graph, interventions, schedule
from direct_local_pairing import EXAMPLE, collect, read

ROOT = Path(__file__).resolve().parents[1] / "direct-local-stories"
TEST = range(16072, 16092)
ARMS = ("original", "reset", "four", "full", "old")
CONTROLS = ("no-write", "block-e", "block-i", *SWAPS)
CASES = list(product(TEST, (0, 3), ARMS))
PREFIX = (EXAMPLE, "--local-pairing", "transfer", "stories")
COMMANDS = [(*PREFIX, s, d, arm) for s, d, arm in CASES]


def inspect(row, order, held=True, steps=3):
    seed, shift = int(row["seed"]), int(row["shift"])
    codes = [int(c, 16) for c in row["order"]]
    stream = [int(c, 36) for c in row["events"]]
    assert codes and codes == order[:len(codes)] and all(t <= 21 for t in stream)
    assert stream and 21 not in stream[:-1]
    tied = stream[-1] == 21
    assert (len(stream) - tied) * steps == int(row["ticks"])
    if tied:
        assert 4 * (len(codes) - 1) < len(stream) <= 4 * len(codes)
    else:
        assert len(stream) == 4 * len(order) and len(codes) == len(order)

    stats = Counter(ties=int(tied))
    for n, code in enumerate(codes):
        noun, prompted = code % 8, code >= 8
        events = stream[n*4:(n+1)*4]
        assert len(events) >= 2 + prompted and events[0] == noun
        if prompted:
            excluded = (noun + seed) % 4
            assert events[1] == 16 + (excluded if held else int(excluded == 0))
        if events[-1] == 21:
            assert tied and n == len(codes) - 1
            break
        _, modal, verb, stop = events
        expected = 8 + (noun + shift) % 8
        if not 16 <= modal < 20:
            stats["modal"] += 1
            stats["early_first"] += int(modal == 20)
        elif verb != expected:
            stats["verb"] += 1
            stats["early_second"] += int(verb == 20)
            stats["wrong_animal"] += int(8 <= verb < 16)
        elif stop != 20:
            stats["end"] += 1
        else:
            stats["held" if prompted else "free"] += 1
            stats["correct"] += 1
            stats[n // 64] += 1
    return stats


def load(rows):
    results = {}
    signs = {s: {} for s in TEST}
    for seed, shift, arm in CASES:
        order = schedule(seed, offset=930000)
        links = {}
        for label in ((arm, *CONTROLS) if arm == "full" else (arm,)):
            row = next(rows)
            key = label, seed, shift
            assert key == (row["arm"], int(row["seed"]), int(row["shift"]))
            stats = inspect(row, order)
            links[label] = graph(row, signs[seed], width=21)
            for _, _, p, w in links[label].values():
                stats[p] += int(w > 0 and label != "block-" + p.lower())
            results[key] = stats
        if arm == "full":
            assert links[arm] == links["no-write"]
            interventions(links, arm)
    assert next(rows, None) is None
    return results


def report(rows):
    results = load(rows)
    totals = {}
    print("arm perfect correct free held quarters, errors modal verb end, premature stops,",
          "wrong animal, ties, active E I, quality")
    for a in (*ARMS, *CONTROLS):
        total = totals[a] = Counter()
        complete = 0
        for s in TEST:
            pair = results[a, s, 0] + results[a, s, 3]
            complete += pair["correct"] == 512
            total.update(pair)
        cols = ("correct", "free", "held", 0, 1, 2, 3, "modal", "verb", "end",
                "early_first", "early_second", "wrong_animal", "ties", "E", "I")
        print(a, complete, *(total[k] for k in cols), min(total["free"], total["held"]) >= 4864)

    def paired(arm, seed):
        return results[arm, seed, 0]["correct"] + results[arm, seed, 3]["correct"]
    for refs in (["reset"], ["original"], ["four"], ["old"], SWAPS, ["no-write"]):
        diff = [paired("full", s)-mean(paired(a, s) for a in refs) for s in TEST]
        kinds = [totals["full"][k] - mean(totals[a][k] for a in refs) for k in ("free", "held")]
        wins = sum(d > 0 for d in diff)
        passes = sum(diff) >= 512 and wins >= 14 and (refs[0] != "reset" or min(kinds) > 0)
        print("full vs", refs[0], sum(diff), kinds, wins, interval(diff), passes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--report", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.collect:
        collect(args.collect, COMMANDS, args.jobs)
    report(read(args.collect or args.report, COMMANDS))
