"""Audit strict H70-K recall and intersect successful prefixes across fillers."""

import argparse
import csv
from itertools import product
from pathlib import Path
import re
import sys

import h70_diversity_report as diversity

HEADER = ("seed", "filler_seed", "arm", "strict_mask")
REFERENCE = Path(__file__).resolve().parents[1] / "h70-diversity.tsv"
FILLERS = (0, *(f for _, fillers in diversity.COHORTS.values() for f in fillers))
TRIALS = 240


def read(paths, reference=REFERENCE):
    masks = {}
    for path in paths:
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream, delimiter="\t")
            if tuple(reader.fieldnames or ()) != HEADER:
                raise ValueError(f"{path}: wrong header")
            for row in reader:
                if None in row or None in row.values():
                    raise ValueError(f"{path}:{reader.line_num}: wrong column count")
                key = (int(row["seed"]), int(row["filler_seed"]), row["arm"])
                if key in masks:
                    raise ValueError(f"{path}: duplicate {key}")
                if not re.fullmatch(r"[0-9a-f]{60}", row["strict_mask"]):
                    raise ValueError(f"{key}: invalid strict mask")
                masks[key] = int(row["strict_mask"], 16)
    expected = set(product(diversity.SEEDS, FILLERS, diversity.ARMS))
    if set(masks) != expected:
        raise ValueError(f"unmatched design cells: {len(expected ^ masks.keys())}")
    prior = diversity.read([reference])
    for key, mask in masks.items():
        seed, filler, arm = key
        # At zero delay the reference already checks equality across all fillers.
        original = prior[seed, filler or diversity.COHORTS["random"][1][0], 64 if filler else 0, arm]
        if 4 * mask.bit_count() > original["before_all"]:
            raise ValueError(f"{key}: strict hits exceed H70-K before_all")
    return masks


def totals(masks, seeds, fillers, boundary, group):
    trials = initial = robust = kept = 0
    for seed, suffix in product(seeds, diversity.GROUPS[group]):
        arm = f"{boundary}-{suffix}"
        start = masks[seed, 0, arm]
        common = (1 << TRIALS) - 1
        for filler in fillers:
            common &= masks[seed, filler, arm]
        trials += TRIALS
        initial += start.bit_count()
        robust += common.bit_count()
        kept += (common & start).bit_count()
    return trials, initial, robust, kept


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--combine", action="store_true")
    args = parser.parse_args()
    masks = read(args.paths, args.reference)
    if args.combine:
        writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
        writer.writerow(HEADER)
        writer.writerows((*key, f"{masks[key]:060x}") for key in sorted(masks))
        return
    print("cohort", "boundary", "arm", "trials", "initial", "robust", "kept", sep="\t")
    for cohort, (seeds, fillers) in diversity.COHORTS.items():
        for boundary, group in product(diversity.BOUNDARIES, diversity.GROUPS):
            counts = totals(masks, seeds, fillers, boundary, group)
            print(cohort, boundary, group, *counts, sep="\t")


if __name__ == "__main__":
    main()
