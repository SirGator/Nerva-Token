"""Audit whether local E/I circuits still combine two cues after quiet ticks."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import mean

from direct_local_pairing import collect, read
from direct_local_continuity import target
from direct_local_series import audit, summary, GAPS
from direct_local_switch import SWAPS, PREFIX

ROOT = Path(__file__).resolve().parents[1] / "direct-local-delay"
DEV = range(15980, 15986)
TEST = range(15986, 16006)
GRID = [f"{i}/{c}/{w}" for i, c, w in product((30, 45, 60, 75, 90), (30, 50, 70), (0, 1))]
OLD = "30/30/0"


def experiment(root, run, stage, seeds, names, jobs, controls=None):
    path = root / stage
    commands = [(*PREFIX, "delay", s, d, name, *(("controls",) if name == controls else ()))
                for name, s, d in product(names, seeds, (0, 1))]
    if run:
        collect(path, commands, jobs)
    return read(path, commands)


def costs(name):
    spaced = name.endswith("/1")
    quiet = sum((0, 4, 1, 3, 2)[n % 5] for n in range(1024)) if spaced else 0
    return 1024*4*4*4 + quiet*12


def rank(runs, name, seeds=DEV, n=64):
    arms = [(name, g, 0) for g in GAPS[:4]]
    paired = sum(all(sum(x[0] for x in runs[a, s, d]) == n
                     for a, d in product(arms, (0, 1))) for s in seeds)
    counts = [sum(x[0] for s, d in product(seeds, (0, 1)) for x in runs[a, s, d])
              for a in arms]
    prob = sum(x[3] for a, s, d in product(arms, seeds, (0, 1)) for x in runs[a, s, d])
    i, c, _ = map(int, name.split("/"))
    print(name, counts, paired, round(prob/(len(arms)*len(seeds)*2*n), 6), costs(name))
    return min(counts), sum(counts), paired, prob, -costs(name), -c, -i


def selection(root, run, jobs):
    rows = experiment(root, run, "screen", DEV, GRID, jobs)
    runs = audit(rows, DEV, list(product(GRID, GAPS[:4], (0,))), length=64)
    choice = max(GRID, key=lambda a: rank(runs, a))
    print("choice", choice, flush=True)
    return choice


def controls(choice):
    cell = choice.rsplit("/", 1)[0]
    return list(dict.fromkeys([choice, OLD, "30/30/1", cell+"/0", cell+"/1"]))


def errors(rows, choice, stats):
    for r in rows:
        if r["arm"] == choice and r["clear"] == "0":
            key = int(r["gap"])
            y = target(int(r["case"]), int(r["shift"]))[0]
            picked = int(r["color"])
            if picked == y:
                kind = "correct" if r["stop"] == "4" else "terminator"
            elif picked == 4:
                kind = "early"
            elif picked == 1-y:
                kind = "opposite"
            else:
                kind = "other"
            stats[key, kind] += 1
        yield r


def evaluate(root, run, choice, jobs):
    profiles = controls(choice)
    rows = experiment(root, run, "test", TEST, profiles, jobs, choice)
    arms = list(product(profiles, GAPS, (0,)))
    arms += list(product((choice,), GAPS, (1,)))
    arms += list(product(("cells",), GAPS, (0,)))
    arms += list(product(("block-e", "block-i", *SWAPS), (0, 4), (0,)))
    stats = Counter()
    runs = audit(errors(rows, choice, stats), TEST, arms)
    scores = {a: summary(runs, TEST, a) for a in arms}
    for g in GAPS:
        key = (choice, g, 0)
        stable = sum(all(sum(x[0] for x in runs[key, s, d]) >= 244 for d in (0, 1))
                     for s in TEST)
        local = scores[key][1]
        assert stats[g, "correct"] == sum(local.values())
        print("early stop, opposite color, wrong end, other", g,
              *(stats[g, k] for k in ("early", "opposite", "terminator", "other")))
        print("delay", g, sum(local.values()), stable, sum(local.values()) >= 9728 and stable >= 16)
        for label, other, required in (("vs old", (OLD, g, 0), 1024),
                                       ("vs cleared", (choice, g, 1), 512)):
            diffs = [local[s] - scores[other][1][s] for s in TEST]
            wins = sum(d > 0 for d in diffs)
            print(label, g, sum(diffs), wins, sum(diffs) >= required and wins >= 14)
        if g in (0, 4):
            gain = [scores[key][2][s] - mean(scores[a, g, 0][2][s] for a in SWAPS)
                    for s in TEST]
            wins = sum(x > 0 for x in gain)
            print("I specificity", g, round(mean(gain), 6), wins, mean(gain) >= .03 and wins >= 14)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--report", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    base = args.collect or args.report
    pick = selection(base, args.collect, args.jobs)
    evaluate(base, args.collect, pick, args.jobs)
