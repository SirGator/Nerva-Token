"""Audit H86 D training losses and greedy outputs on omitted and seen pairs."""

import argparse
import csv
from collections import Counter
from itertools import product
from math import fsum, isfinite
from pathlib import Path

import h85_transfer
from h85_report import SEEDS, TARGETS, tab
from h85_transfer import DEFAULT_MAIN, FILLERS, STORIES

HEADER = "seed omit_season omit_animal step loss filler story season animal generated".split()
STEPS = (0, 3)
PAIRS = ("held", "seen")
DEFAULT_BASELINE = DEFAULT_MAIN.with_name("h85-transfer.tsv")


def read(path, baseline=DEFAULT_BASELINE, main=DEFAULT_MAIN):
    prior = h85_transfer.read(baseline, main)
    cells = {key: Counter() for key in product(SEEDS, FILLERS, PAIRS, STEPS)}
    losses, seen = {}, set()
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
        if next(reader, None) != HEADER:
            raise ValueError(f"{path}: wrong header")
        for row in reader:
            try:
                seed, os, oa, step, loss, filler, story, season, animal, generated = row
                seed, step, story = map(int, (seed, step, story))
                omit, case = (os, oa), (season, animal)
                key = (seed, omit, step, filler, story, case)
                if (seed not in SEEDS or omit not in TARGETS or step not in STEPS
                        or filler not in FILLERS or story not in STORIES or case not in TARGETS):
                    raise ValueError(f"unknown condition {key}")
                if key in seen:
                    raise ValueError(f"duplicate {key}")
                seen.add(key)
                value = float(loss)
                if not isfinite(value) or value < 0 or losses.setdefault((seed, omit, step), value) != value:
                    raise ValueError(f"invalid or inconsistent training loss for {key}")
                words = tuple(generated.split())
                if len(words) != 7 or " ".join(words) != generated:
                    raise ValueError("expected seven space-separated tokens")
                if case == omit and step == 0:
                    if words != prior[seed, "Fast", filler, "Reweighted", story, case]:
                        raise ValueError(f"{key} differs from H85 transfer")
                cell = cells[seed, filler, "held" if case == omit else "seen", step]
                target = TARGETS[case]
                cell["n"] += 1
                cell["animal"] += words[0] == target[0]
                cell["season"] += words[4] == target[4]
                cell["exact"] += words == target
            except ValueError as exc:
                raise ValueError(f"{path}:{reader.line_num}: {exc}") from exc
    for key in product(SEEDS, TARGETS, STEPS, FILLERS, STORIES, TARGETS):
        if key not in seen:
            raise ValueError(f"missing {key}")
    return cells, losses


def report(cells, losses):
    tab("filler", "pairs", "step", "n", "animal_pct", "season_pct", "exact_pct",
        "min_seed_exact_pct", "max_seed_exact_pct")
    for filler, pairs, step in product(FILLERS, PAIRS, STEPS):
        group = [cells[s, filler, pairs, step] for s in SEEDS]
        pooled = sum(group, Counter())
        rates = [100*c["exact"]/c["n"] for c in group]
        tab(filler, pairs, step, pooled["n"],
            *(f"{100*pooled[m]/pooled['n']:.3f}" for m in ("animal", "season", "exact")),
            f"{min(rates):.3f}", f"{max(rates):.3f}")
    tab("filler", "pairs", "role", "mean_pp", "seeds_ge_5pp", "consistent", *(f"pp_{s}" for s in SEEDS))
    for filler, pairs in product(FILLERS, PAIRS):
        role = "primary" if (filler, pairs) == ("Balanced", "held") else "diagnostic"
        gains = [cells[s, filler, pairs, 3]["exact"] - cells[s, filler, pairs, 0]["exact"] for s in SEEDS]
        n = cells[SEEDS[0], filler, pairs, 0]["n"]
        count = sum(100*x >= 5*n for x in gains)
        tab(filler, pairs, role, f"{100*sum(gains)/(n*len(gains)):.3f}", f"{count}/{len(gains)}",
            "yes" if count >= 8 else "no", *(f"{100*x/n:.3f}" for x in gains))
    folds = list(product(SEEDS, TARGETS))
    means = [fsum(losses[s, case, step] for s, case in folds) / len(folds) for step in STEPS]
    improved = sum(losses[s, case, 3] < losses[s, case, 0] for s, case in folds)
    tab("folds", "mean_loss_0", "mean_loss_3", "improved_folds")
    tab(len(folds), *(f"{v:.9g}" for v in means), improved)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--main", type=Path, default=DEFAULT_MAIN)
    args = parser.parse_args()
    report(*read(args.data, args.baseline, args.main))


if __name__ == "__main__":
    main()
