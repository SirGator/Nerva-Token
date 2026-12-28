"""Audit matched regional gains and transmitted versus raw presynaptic signals."""
import argparse
from itertools import product
from pathlib import Path
from statistics import mean

from direct_local_onset import CONTROLS, MEASURES, PREFIX, SIZES, SWAPS, interval, load, summary

ROOT = Path(__file__).resolve().parents[1] / "direct-local-flow"
DEV = range(16138, 16144)
TEST = range(16144, 16164)
FIELDS = (("24", "mix2"), ("3", "17"), ("1", "3"), ("3", "17"), ("1", "3"))
ARMS = ["/".join([*cfg, mode, mode]) for *cfg, mode in product(*FIELDS, ("0", "1"))]


def commands(seeds, arms, selected=None):
    return [(*PREFIX, "onset", "flow", s, d, arm, *(("controls",) if arm == selected else ()))
            for s, d, arm in product(seeds, (0, 3), arms)]


def selection(root, jobs=None):
    data = load(root / "screen", DEV, ARMS, jobs=jobs, build=commands)
    scores = {a: summary(data, DEV, a) for a in ARMS}
    choice = max(sorted(ARMS), key=scores.get)
    print("choice", choice, scores[choice], flush=True)
    return choice


def flip(selected, field):
    parts = selected.split("/")
    a, b = FIELDS[field]
    assert parts[field] in (a, b)
    parts[field] = a if parts[field] == b else b
    return "/".join(parts)


def comparisons(selected):
    both = [e+"/3/3/3/3/0/0" for e in FIELDS[0]]
    main = selected.split("/")[0] + "/3/3/3/3/0/0"
    profiles = [selected, main, *(flip(selected, k) for k in range(5)),
                *("/".join([*selected.split("/")[:5], g, x])
                  for g, x in product("01", repeat=2)), *both]
    return main, list(dict.fromkeys(profiles))


def confirmation(root, selected, jobs=None):
    main, arms = comparisons(selected)
    compare(root, selected, jobs, main, arms, TEST, commands)


def compare(root, selected, jobs, main, arms, seeds, build, duration=None):
    assert len(seeds) == 20
    data = load(root / "test", seeds, arms, selected, jobs, build=build, duration=duration)
    scores = {a: summary(data, seeds, a) for a in [*arms, "random", *CONTROLS]}

    def pair(s, a, key):
        return data[a, s, 0][key] + data[a, s, 3][key]

    diff = [sum((pair(s, selected, k) - pair(s, main, k))*(256//n)
                for k, n in zip(MEASURES[:4], SIZES)) for s in seeds]
    wins = sum(d > 0 for d in diff)
    differences = [sum(pair(s, selected, k) - pair(s, main, k) for s in seeds)/(40*n)
                   for k, n in zip(MEASURES[:4], SIZES)]
    gain = (scores[selected][0] - scores[main][0]) / (40 * 256)
    print("main", main, "minimum gain", gain, "mean change", interval(diff, 2048), wins,
          "individual", differences, gain >= 0.1 and wins >= 14 and min(differences) >= -0.02)

    def series(s, a):
        return pair(s, a, "free") + pair(s, a, "given")
    for refs in (["random"], SWAPS, ["no-write"]):
        effect = [series(s, selected) - mean(series(s, a) for a in refs) for s in seeds]
        wins = sum(d > 0 for d in effect)
        print("control", refs[0], sum(effect), interval(effect, 1024), wins,
              sum(effect) >= 512 and wins >= 14)
    for a in dict.fromkeys((selected, main)):
        for name in MEASURES:
            print(a, name, "modal early verb early end", *(sum(
                pair(s, a, (name, k)) for s in seeds)
                for k in ("modal", "early_first", "verb", "early_second", "end")))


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
