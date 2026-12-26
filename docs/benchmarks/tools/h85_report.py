"""Audit and score H85 seven-word greedy continuations from the raw corpus."""

import argparse
import csv
from collections import Counter
from itertools import product
from pathlib import Path

HEADER = "seed arm gap story season animal generated".split()
SEEDS = range(12201, 12211)
ARMS = ("Fast", "End", "Static", "Erase", "Blank")
STORIES = {0: 1, 16: 24, 32: 24, 64: 24}
SEASONS = {"Winter": "schneit", "Sommer": "donnert"}
ANIMALS = {"Hund": "bellt", "Hahn": "kräht", "Frosch": "quakt"}
TARGETS = {(s, a): (ANIMALS[a], "er", ".", "Draußen", SEASONS[s], "es", ".")
           for s, a in product(SEASONS, ANIMALS)}
# Denominator of each rate per matched group of six prompts.
BASES = dict(animal=6, season=6, both=6, exact=6, token=42, animal_blocks=2, season_pairs=3, all_six=1)


def read(path):
    groups = {}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
        if next(reader, None) != HEADER:
            raise ValueError(f"{path}: wrong header")
        for row in reader:
            try:
                seed, arm, gap, story, season, animal, generated = row
                seed, gap, story = int(seed), int(gap), int(story)
                key = (seed, arm, gap, story)
                case = (season, animal)
                if (seed not in SEEDS or arm not in ARMS or not 0 <= story < STORIES.get(gap, 0)
                        or case not in TARGETS):
                    raise ValueError(f"unknown condition {key} {case}")
                words = tuple(generated.split())
                if len(words) != 7 or " ".join(words) != generated:
                    raise ValueError("expected seven space-separated tokens")
                group = groups.setdefault(key, {})
                if case in group:
                    raise ValueError(f"duplicate {key} {case}")
                group[case] = words
            except ValueError as exc:
                raise ValueError(f"{path}:{reader.line_num}: {exc}") from exc
    for seed, arm, gap in product(SEEDS, ARMS, STORIES):
        for story in range(STORIES[gap]):
            key = (seed, arm, gap, story)
            group = groups.get(key, {})
            if group.keys() != TARGETS.keys():
                raise ValueError(f"incomplete group {key}")
            if arm == "Blank" and len(set(group.values())) != 1:
                raise ValueError(f"Blank output depends on cues in {key}")
    return groups


def score(group):
    counts = Counter(groups=1)
    for case, words in group.items():
        target = TARGETS[case]
        animal, season = words[0] == target[0], words[4] == target[4]
        counts["animal"] += animal
        counts["season"] += season
        counts["both"] += animal and season
        counts["exact"] += words == target
        counts["token"] += sum(x == y for x, y in zip(words, target))
    for s in SEASONS:
        counts["animal_blocks"] += all(group[s, a][0] == verb for a, verb in ANIMALS.items())
    for a in ANIMALS:
        same_prefix = len({group[s, a][:4] for s in SEASONS}) == 1
        counts["season_pairs"] += same_prefix and all(group[s, a][4] == verb for s, verb in SEASONS.items())
    counts["all_six"] = int(counts["exact"] == 6)
    return counts


def passes(arms):
    fast = arms["Fast"]
    n = 6 * fast["groups"]
    return (3 * fast["exact"] >= 2 * n
            and all(10 * (fast["exact"] - arms[a]["exact"]) >= n for a in ("Static", "Erase", "Blank"))
            and fast["animal_blocks"] >= fast["groups"]
            and 2 * fast["season_pairs"] >= 3 * fast["groups"])


def tab(*args):
    print(*args, sep="\t")


def report(groups):
    totals = {(s, a, g): Counter() for s, a, g in product(SEEDS, ARMS, STORIES)}
    for (seed, arm, gap, _), group in groups.items():
        totals[seed, arm, gap].update(score(group))
    tab("gap", "arm", "n", *(m + "_pct" for m in BASES))
    for gap, arm in product(STORIES, ARMS):
        pooled = sum((totals[s, arm, gap] for s in SEEDS), Counter())
        n = pooled["groups"]
        tab(gap, arm, 6*n, *(f"{100*pooled[m]/(n*base):.3f}" for m, base in BASES.items()))
    tab("gap", "role", "graphs", "decision", "passing_seeds", "fast_wins", "ties", "end_wins",
        "mean_fast_minus_end_pp", *(f"gain_{s}_pp" for s in SEEDS))
    for gap in (16, 32, 64):
        winners, gains = [], []
        for seed in SEEDS:
            arms = {a: totals[seed, a, gap] for a in ARMS}
            if passes(arms):
                winners.append(seed)
            gains.append(arms["Fast"]["exact"] - arms["End"]["exact"])
        n = 6 * STORIES[gap]
        tab(gap, "primary" if gap == 64 else "diagnostic", f"{len(winners)}/{len(SEEDS)}",
            "pass" if len(winners) >= 8 else "fail", ",".join(map(str, winners)) or "-",
            sum(x > 0 for x in gains), gains.count(0), sum(x < 0 for x in gains),
            f"{100*sum(gains)/(n*len(SEEDS)):.3f}", *(f"{100*x/n:.3f}" for x in gains))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    report(read(parser.parse_args().data))


if __name__ == "__main__":
    main()
