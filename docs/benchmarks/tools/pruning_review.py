"""Prepare and score blinded full-versus-pruned continuation reviews."""

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

from prose_blind_review import FIELDS, blind_pairs, score
from prose_update_budget import write_table
from pruning_generation import CHARACTERS, SAMPLE_SEEDS

ARMS = ("full", "pruned")


def read_pairs(path):
    pairs = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            key = row["ebook"], int(row["offset"]), row["model_seed"], int(row["sample_seed"])
            arm = row["arm"]
            pair = pairs.setdefault(key, {})
            if (arm not in ARMS or arm in pair or len(row["continuation"]) != CHARACTERS
                    or key[-1] not in SAMPLE_SEEDS):
                raise ValueError(f"{key}: invalid or duplicate continuation")
            pair[arm] = row["prompt"], row["continuation"]
    for model in {key[2] for key in pairs}:
        for seed in SAMPLE_SEEDS:
            if sum(key[2:] == (model, seed) for key in pairs) != 20:
                raise ValueError(f"{model}/{seed}: expected 20 paired prompts")
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("continuations", type=Path)
    parser.add_argument("review", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--sample-per-stratum", type=int,
                        help="sample this many pairs per book, model seed and sampling seed")
    args = parser.parse_args()
    pairs = read_pairs(args.continuations)
    if args.sample_per_stratum is not None:
        strata = defaultdict(list)
        for key in sorted(pairs):
            book, _, model, sampling = key
            strata[book, model, sampling].append(key)
        count = args.sample_per_stratum
        if not strata or count < 1 or any(len(keys) < count for keys in strata.values()):
            parser.error("sample size must fit every stratum")
        selector = random.Random(args.seed)
        pairs = {key: pairs[key] for keys in strata.values() for key in selector.sample(keys, count)}
    cases = blind_pairs(pairs, args.seed, arms=ARMS)
    if args.score:
        print(json.dumps(score(args.review, cases, arms=ARMS), indent=2))
    else:
        if args.review.exists():
            parser.error("review output already exists")
        write_table(args.review, FIELDS, ((case, *texts, "", "", "", "")
                                         for case, (texts, _) in cases.items()))


if __name__ == "__main__":
    main()
