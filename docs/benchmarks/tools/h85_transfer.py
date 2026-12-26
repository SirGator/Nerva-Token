"""Audit H85 filler and held-out combination transfer at gap 64."""

import argparse
import csv
from collections import Counter
from itertools import product
from pathlib import Path

import h85_report
from h85_report import SEEDS, TARGETS, tab

HEADER = "seed arm filler fit story season animal generated".split()
ARMS = ("Fast", "End")
FILLERS = ("Balanced", "Drawn")
FITS = ("Full", "Holdout", "Reweighted")
STORIES = range(h85_report.STORIES[64])
DEFAULT_MAIN = Path(__file__).resolve().parents[1] / "h85.tsv"


def read(path, main):
    rows = {}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
        if next(reader, None) != HEADER:
            raise ValueError(f"{path}: wrong header")
        for row in reader:
            try:
                seed, arm, filler, fit, story, season, animal, generated = row
                seed, story = int(seed), int(story)
                case = (season, animal)
                key = (seed, arm, filler, fit, story, case)
                if (seed not in SEEDS or arm not in ARMS or filler not in FILLERS or fit not in FITS
                        or story not in STORIES or case not in TARGETS):
                    raise ValueError(f"unknown condition {key}")
                words = tuple(generated.split())
                if len(words) != 7 or " ".join(words) != generated:
                    raise ValueError("expected seven space-separated tokens")
                if key in rows:
                    raise ValueError(f"duplicate {key}")
                rows[key] = words
            except ValueError as exc:
                raise ValueError(f"{path}:{reader.line_num}: {exc}") from exc
    prior = h85_report.read(main)
    for key in product(SEEDS, ARMS, FILLERS, FITS, STORIES, TARGETS):
        if key not in rows:
            raise ValueError(f"missing {key}")
        seed, arm, filler, fit, story, case = key
        if (filler, fit) == ("Balanced", "Full") and rows[key] != prior[seed, arm, 64, story][case]:
            raise ValueError(f"{key} differs from H85 gap 64")
    return rows


def report(rows):
    tab("arm", "filler", "fit", "n", "animal_pct", "season_pct", "exact_pct", "token_pct",
        "min_seed_exact_pct", "max_seed_exact_pct")
    held = {}
    for arm, filler, fit in product(ARMS, FILLERS, FITS):
        animal = season = tokens = 0
        by_seed, by_case = Counter(), Counter()
        for seed, story, case in product(SEEDS, STORIES, TARGETS):
            words = rows[seed, arm, filler, fit, story, case]
            target = TARGETS[case]
            animal += words[0] == target[0]
            season += words[4] == target[4]
            tokens += sum(x == y for x, y in zip(words, target))
            by_seed[seed] += words == target
            by_case[case] += words == target
        per_seed = len(STORIES) * len(TARGETS)
        n = len(SEEDS) * per_seed
        tab(arm, filler, fit, n, *(f"{100*x/n:.3f}" for x in (animal, season, sum(by_seed.values()))),
            f"{100*tokens/(7*n):.3f}", *(f"{100*f(by_seed.values())/per_seed:.3f}" for f in (min, max)))
        if fit != "Full":
            held[arm, filler, fit] = by_case
    # Each combination uses its own head. No matched-group test across heads.
    tab("arm", "filler", "fit", "n_per_holdout", *(f"{s}_{a}_exact_pct" for s, a in TARGETS))
    n = len(SEEDS) * len(STORIES)
    for key, counts in held.items():
        tab(*key, n, *(f"{100*counts[case]/n:.3f}" for case in TARGETS))
    # Only Full has the same head for all six counterfactuals.
    tab("arm", "filler", "fit", "animal_blocks_pct", "season_pairs_pct", "all_six_pct")
    for arm, filler in product(ARMS, FILLERS):
        pooled = Counter()
        for seed, story in product(SEEDS, STORIES):
            group = {c: rows[seed, arm, filler, "Full", story, c] for c in TARGETS}
            pooled.update(h85_report.score(group))
        metrics = ("animal_blocks", "season_pairs", "all_six")
        tab(arm, filler, "Full", *(f"{100*pooled[m]/(n*h85_report.BASES[m]):.3f}" for m in metrics))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--main", type=Path, default=DEFAULT_MAIN)
    args = parser.parse_args()
    report(read(args.data, args.main))


if __name__ == "__main__":
    main()
