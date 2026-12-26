"""Audit H86 width controls and size replication on fresh seeds."""

import argparse
import csv
from itertools import product
from pathlib import Path

import h86_report
from h85_report import SEEDS, TARGETS, tab
from h85_transfer import FILLERS, STORIES

FRESH = range(12301, 12311)
WIDTH = ("Original/256", "Original/128", "Matched/128", "Matched/256")
REPLICA = ("128", "256")
WIDTH_HEADER = "seed energy features filler story season animal generated".split()
REPLICA_HEADER = "seed neurons filler story season animal generated".split()


def records(path, header):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
        if next(reader, None) != header:
            raise ValueError(f"{path}: wrong header")
        for row in reader:
            if len(row) != len(header):
                raise ValueError(f"{path}:{reader.line_num}: wrong column count")
            yield row


def read(path, baseline=None):
    width = baseline is not None
    header, seeds, arms = (WIDTH_HEADER, SEEDS, WIDTH) if width else (REPLICA_HEADER, FRESH, REPLICA)
    cells = {key: {} for key in product(seeds, arms, FILLERS)}
    for seed, *condition, filler, story, season, animal, generated in records(path, header):
        key = (int(seed), "/".join(condition), filler)
        case = (season, animal)
        item = (int(story), case)
        if key not in cells or item[0] not in STORIES or case not in TARGETS:
            raise ValueError(f"{path}: unknown condition {key} {item}")
        if item in cells[key]:
            raise ValueError(f"{path}: duplicate {key} {item}")
        words = tuple(generated.split())
        if len(words) != 7 or " ".join(words) != generated:
            raise ValueError(f"{path}: expected seven space-separated tokens")
        cells[key][item] = words
    for key, rows in cells.items():
        if len(rows) != len(STORIES) * len(TARGETS):
            raise ValueError(f"{path}: incomplete {key}")
    if width:
        remaining = {(s, f, i, c): words for (s, a, f), rows in cells.items() if a == "Original/256"
                     for (i, c), words in rows.items()}
        for row in records(baseline, h86_report.HEADER):
            seed, n, size, arm, filler, fit, story, season, animal, generated = row
            if (n, size, arm, fit) != ("256", "48", "Fast", "Reweighted"):
                continue
            key = (int(seed), filler, int(story), (season, animal))
            if remaining.pop(key, None) != tuple(generated.split(" ")):
                raise ValueError(f"{key} differs from H86 or duplicate reference")
        if remaining:
            raise ValueError(f"incomplete H86 reference: {len(remaining)} missing")
    return cells


def report(width, replica):
    n = len(STORIES) * len(TARGETS)
    runs = (("width", width, WIDTH, SEEDS), ("replica", replica, REPLICA, FRESH))
    tab("run", "arm", "filler", "n", "animal_pct", "season_pct", "exact_pct", "min_seed_exact_pct", "max_seed_exact_pct")
    hits = {}
    for run, cells, arms, seeds in runs:
        for arm, filler in product(arms, FILLERS):
            animal = season = 0
            exact = []
            for seed in seeds:
                count = 0
                for (_, case), words in cells[seed, arm, filler].items():
                    target = TARGETS[case]
                    animal += words[0] == target[0]
                    season += words[4] == target[4]
                    count += words == target
                exact.append(count)
            hits[arm, filler] = exact
            total = len(seeds) * n
            tab(run, arm, filler, total, *(f"{100*x/total:.3f}" for x in (animal, season, sum(exact))),
                f"{100*min(exact)/n:.3f}", f"{100*max(exact)/n:.3f}")
    for run, _, arms, seeds in runs:
        tab("run", "arm", "reference", "filler", "mean_pp", "seeds_ge_5pp", "consistent", *(f"pp_{s}" for s in seeds))
        for arm, filler in product(arms[1:], FILLERS):
            gains = [x-y for x, y in zip(hits[arm, filler], hits[arms[0], filler])]
            count = sum(100*x >= 5*n for x in gains)
            tab(run, arm, arms[0], filler, f"{100*sum(gains)/(n*len(seeds)):.3f}", f"{count}/{len(seeds)}",
                "yes" if count >= 8 else "no", *(f"{100*x/n:.3f}" for x in gains))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("width", type=Path)
    parser.add_argument("replica", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    report(read(args.width, args.baseline or args.width.with_name("h86.tsv")), read(args.replica))


if __name__ == "__main__":
    main()
