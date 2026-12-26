"""Audit H86 continuations and compare paired exact sequence counts."""

import argparse
import csv
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path

import h85_transfer
from h85_report import SEEDS, TARGETS, tab
from h85_transfer import DEFAULT_MAIN, FILLERS, FITS, STORIES

HEADER = "seed neurons stories arm filler fit story season animal generated".split()
NEURONS = (128, 256)
TRAINING = (48, 144)
ARMS = ("Fast", "Predict", "Mirror")
DEFAULT_BASELINE = DEFAULT_MAIN.with_name("h85-transfer.tsv")


@dataclass
class Counts:
    animal: int = 0
    season: int = 0
    exact: int = 0
    seen: set = field(default_factory=set)


def read(path, baseline=DEFAULT_BASELINE, main=DEFAULT_MAIN):
    prior = h85_transfer.read(baseline, main)
    cells = {key: Counts() for key in product(SEEDS, NEURONS, TRAINING, ARMS, FILLERS, FITS)}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
        if next(reader, None) != HEADER:
            raise ValueError(f"{path}: wrong header")
        for row in reader:
            try:
                seed, neurons, stories, arm, filler, fit, story, season, animal, generated = row
                seed, neurons, stories, story = map(int, (seed, neurons, stories, story))
                key = (seed, neurons, stories, arm, filler, fit)
                case = (season, animal)
                if key not in cells or story not in STORIES or case not in TARGETS:
                    raise ValueError(f"unknown condition {key} {story} {case}")
                words = tuple(generated.split())
                if len(words) != 7 or " ".join(words) != generated:
                    raise ValueError("expected seven space-separated tokens")
                cell = cells[key]
                if (story, case) in cell.seen:
                    raise ValueError(f"duplicate {key} {story} {case}")
                if (neurons, stories, arm) == (128, 48, "Fast"):
                    if words != prior[seed, arm, filler, fit, story, case]:
                        raise ValueError(f"{key} {story} {case} differs from H85 transfer")
                cell.seen.add((story, case))
                target = TARGETS[case]
                cell.animal += words[0] == target[0]
                cell.season += words[4] == target[4]
                cell.exact += words == target
            except ValueError as exc:
                raise ValueError(f"{path}:{reader.line_num}: {exc}") from exc
    for key, cell in cells.items():
        if len(cell.seen) != len(STORIES) * len(TARGETS):
            raise ValueError(f"incomplete {key}")
    return cells


def contrasts(cells, seed, filler, fit):
    def exact(n, count, arm="Fast"):
        return cells[seed, n, count, arm, filler, fit].exact

    base = exact(128, 48)
    a = exact(128, 144) - base
    b = exact(256, 48) - base
    c = exact(256, 144) - base
    predict = exact(128, 48, "Predict")
    return {"A_data": a, "B_size": b, "C_both": c, "interaction": c - a - b,
            "Predict-Fast": predict - base, "Predict-Mirror": predict - exact(128, 48, "Mirror")}


def report(cells):
    n = len(STORIES) * len(TARGETS)
    total = n * len(SEEDS)
    tab(*HEADER[1:6], "n", "animal_pct", "season_pct", "exact_pct", "min_seed_exact_pct", "max_seed_exact_pct")
    for key in product(NEURONS, TRAINING, ARMS, FILLERS, FITS):
        group = [cells[(s, *key)] for s in SEEDS]
        hits = [c.exact for c in group]
        pooled = (sum(c.animal for c in group), sum(c.season for c in group), sum(hits))
        tab(*key, total, *(f"{100*x/total:.3f}" for x in pooled), *(f"{100*x/n:.3f}" for x in (min(hits), max(hits))))
    tab("filler", "fit", "role", "contrast", "mean_pp", "seeds_ge_5pp", "consistent", *(f"pp_{s}" for s in SEEDS))
    for filler, fit in product(FILLERS, FITS):
        role = "primary" if (filler, fit) == ("Balanced", "Reweighted") else "diagnostic"
        paired = [contrasts(cells, s, filler, fit) for s in SEEDS]
        for name in paired[0]:
            gains = [p[name] for p in paired]
            count = sum(100*x >= 5*n for x in gains)
            tab(filler, fit, role, name, f"{100*sum(gains)/total:.3f}", f"{count}/{len(SEEDS)}",
                "yes" if count >= 8 else "no", *(f"{100*x/n:.3f}" for x in gains))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--main", type=Path, default=DEFAULT_MAIN)
    args = parser.parse_args()
    report(read(args.data, args.baseline, args.main))


if __name__ == "__main__":
    main()
