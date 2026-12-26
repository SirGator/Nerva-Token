"""Verify H89 selections from the validation continuations and score the test."""
import argparse
import csv
from collections import Counter
from pathlib import Path

from h85_report import TARGETS, score, tab

HEADER = "seed neurons mode stage story chosen".split() + ["_".join(c) for c in TARGETS]
SEEDS = {128: range(12901, 12911), 256: range(12901, 12911), 1000: range(12901, 12904)}
MODES = ("Random", "Diverse", "Nearest", "Adaptive", "Full")


def random64(seed):
    mask = (1 << 64) - 1
    while True:
        seed = (seed + 0x9E3779B97F4A7C15) & mask
        x = ((seed ^ (seed >> 30)) * 0xBF58476D1CE4E5B9) & mask
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
        yield x ^ (x >> 31)


def corpus():
    counts, prefixes = [], set()
    for seed, n in zip(range(89013, 89017), (24, 24, 12, 24)):
        rng = random64(seed)
        for _ in range(n):
            story = tuple(next(rng) % 8 for _ in range(16))
            if story[:4] in prefixes:
                raise ValueError("overlapping prefixes")
            prefixes.add(story[:4])
            counts.append([story.count(i) for i in range(8)]
                          + [4 * story[:4].count(i) for i in range(8)])
    return counts


def selections(seed, counts, validation):
    """Reconstruct the subsets without accessing any test predictions."""
    order = list(range(48))
    rng = random64(seed + 890000)
    for k in range(47, 0, -1):
        j = next(rng) % (k + 1)
        order[k], order[j] = order[j], order[k]

    def distance(i, j):
        return sum(abs(a - b) for a, b in zip(counts[i], counts[j]))

    def extend(chosen, goals):
        for j in goals:
            remaining = [i for i in order if i not in chosen]
            chosen.append(min(remaining, key=lambda i: distance(i, 48 + j)))

    diverse, near, adaptive = order[:4], order[:4], order[:4]
    while len(diverse) < 12:
        remaining = [i for i in order if i not in diverse]
        diverse.append(max(remaining, key=lambda i: min(distance(i, j) for j in diverse)))
    extend(near, range(8))
    for stage in ("Val4", "Val8"):
        yield ("Adaptive", stage), tuple(adaptive)
        # Fewest successful continuations, then fewest matching words. Ties
        # retain increasing validation index, independent of TSV row order.
        stats = [score(validation[stage, j]) for j in range(12)]
        hard = sorted(range(12), key=lambda j: (stats[j]["exact"], stats[j]["token"]))
        extend(adaptive, hard[:4])
    for mode, ids in zip(MODES, (order[:12], diverse, near, adaptive, range(48))):
        yield (mode, "Test"), tuple(ids)


def read(path):
    groups, choices = {}, {}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
        if next(reader, None) != HEADER:
            raise ValueError("unexpected H89 header")
        for row in reader:
            if len(row) != len(HEADER):
                raise ValueError(f"{path}:{reader.line_num}: unexpected field count")
            seed, width, mode, stage, index, ids, *texts = row
            key = int(width), int(seed), mode, stage
            item = *key, int(index)
            chosen = tuple(map(int, ids.split(",")))
            group = {c: tuple(s.split(" ")) for c, s in zip(TARGETS, texts)}
            if (item in groups or choices.setdefault(key, chosen) != chosen
                    or any(len(w) != 7 or "" in w for w in group.values())):
                raise ValueError(f"{path}:{reader.line_num}: invalid group {item}")
            groups[item] = group

    counts = corpus()
    expected = set()
    for width, seeds in SEEDS.items():
        for seed in seeds:
            validation = {(stage, j): groups[width, seed, "Adaptive", stage, j]
                          for stage in ("Val4", "Val8") for j in range(12)}
            for pair, subset in selections(seed, counts, validation):
                key = width, seed, *pair
                if choices.get(key) != subset:
                    raise ValueError(f"selection mismatch {key}")
                expected.update((*key, i) for i in range(24 if pair[1] == "Test" else 12))
    if groups.keys() != expected:
        raise ValueError(f"unmatched groups: {len(expected ^ groups.keys())}")
    return groups


def report(groups):
    totals = {}
    for (width, seed, mode, stage, _), group in groups.items():
        totals.setdefault((width, seed, mode, stage), Counter()).update(score(group))
    tab("neurons", "seeds", "mode", "exact", "n", "pct", "animal_pct", "season_pct",
        "delta_pp", "wins_5pp", "train_inputs", "validation_inputs", "ticks", "fit_rows",
        "extra_fit_rows", "per_seed_hits")
    for width, seeds in SEEDS.items():
        for mode in MODES:
            cells = [totals[width, s, mode, "Test"] for s in seeds]
            hits = [c["exact"] for c in cells]
            delta = [h - totals[width, s, "Random", "Test"]["exact"] for h, s in zip(hits, seeds)]
            n = 144 * len(seeds)
            size = 48 if mode == "Full" else 12
            train = 6 * (15 + size * (31 + 79))
            valid = 2 * 12 * 6 * 79 if mode == "Adaptive" else 0
            extra = 42 * (9 + 17) if mode == "Adaptive" else 0
            tab(width, len(seeds), mode, sum(hits), n,
                *(f"{100*sum(c[k] for c in cells)/n:.3f}" for k in ("exact", "animal", "season")),
                f"{100*sum(delta)/n:+.3f}", sum(100*d >= 5*144 for d in delta),
                train, valid, 4*(train+valid), 42*(1+2*size), extra, ",".join(map(str, hits)))
    wins = [s for s in SEEDS[128] if totals[128, s, "Adaptive", "Test"]["exact"]
            - totals[128, s, "Random", "Test"]["exact"] >= 8]
    tab("primary", "pass" if len(wins) >= 8 else "fail", len(wins), ",".join(map(str, wins)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    report(read(parser.parse_args().data))
