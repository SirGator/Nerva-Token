"""Prepare and score a blind review of matched greedy continuations."""

import argparse
import ast
import csv
import json
import random
from collections import Counter
from pathlib import Path

from prose_update_budget import check, write_table

MODELS = ("nerva", "transformer")
CRITERIA = ("readability", "coherence")
FIELDS = ("case", "prompt", "continuation_a", "continuation_b",
          *(f"{criterion}_{side}" for side in ("a", "b") for criterion in CRITERIA))


def cases_from(path, seed, *, sample_per_book=None, selection_seed=243):
    pairs = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE):
            key = row["ebook"], int(row["target_offset"])
            pair = pairs.setdefault(key, {})
            model = row["model"]
            check(model in MODELS and model not in pair, f"{key}: duplicate or unknown model")
            pair[model] = (ast.literal_eval(row["prompt"]), ast.literal_eval(row["continuation"]))
    return blind_pairs(pairs, seed, sample_per_book=sample_per_book, selection_seed=selection_seed)


def blind_pairs(pairs, seed, *, sample_per_book=None, selection_seed=243, arms=MODELS):
    check(bool(pairs), "no prompt pairs")
    keys = sorted(pairs)
    if sample_per_book is not None:
        check(sample_per_book > 0, "sample size per book must be positive")
        by_book = {}
        for key in keys:
            by_book.setdefault(key[0], []).append(key)
        selection = random.Random(selection_seed)
        chosen = []
        for book, book_keys in by_book.items():
            check(len(book_keys) >= sample_per_book,
                  f"book {book}: fewer than {sample_per_book} prompt pairs")
            chosen.extend(selection.sample(book_keys, sample_per_book))
        keys = sorted(chosen)
    rng = random.Random(seed)
    rng.shuffle(keys)
    orientations = [index % 2 for index in range(len(keys))]
    if rng.randrange(2):
        orientations = [1 - orientation for orientation in orientations]
    rng.shuffle(orientations)
    cases = {}
    for number, (key, orientation) in enumerate(zip(keys, orientations, strict=True), 1):
        pair = pairs[key]
        check(set(pair) == set(arms), f"{key}: incomplete pair")
        models = arms[::-1] if orientation else arms
        (prompt, left), (other, right) = (pair[model] for model in models)
        check(prompt == other, f"{key}: prompt differs within pair")
        cases[str(number)] = ((repr(prompt), repr(left), repr(right)), models)
    return cases


def score(path, cases, arms=MODELS):
    totals = {model: Counter() for model in arms}
    paired = {criterion: Counter() for criterion in CRITERIA}
    seen = set()
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
        check(tuple(reader.fieldnames or ()) == FIELDS, "unexpected review columns")
        for row in reader:
            case = row["case"]
            check(case in cases and case not in seen, f"unknown or duplicate case {case}")
            seen.add(case)
            texts, models = cases[case]
            check(tuple(row[field] for field in FIELDS[1:4]) == texts, f"case {case}: text changed")
            for criterion in CRITERIA:
                ratings = {}
                for side, model in zip(("a", "b"), models, strict=True):
                    value = row[f"{criterion}_{side}"]
                    check(value in ("0", "1", "2"), f"case {case}: missing or invalid {criterion} score")
                    ratings[model] = int(value)
                    totals[model][criterion] += ratings[model]
                first, second = (ratings[model] for model in arms)
                result = "tie" if first == second else arms[int(first < second)]
                paired[criterion][result] += 1
    check(seen == cases.keys(), "review is incomplete")
    return {
        "cases": len(cases),
        "mean_scores": {
            model: {criterion: counts[criterion] / len(cases) for criterion in CRITERIA}
            for model, counts in totals.items()
        },
        "paired": {
            criterion: {result: counts[result] for result in (*arms, "tie")}
            for criterion, counts in paired.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paired", type=Path)
    parser.add_argument("review", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--sample-per-book", type=int, help="sample this many pairs per book")
    parser.add_argument("--selection-seed", type=int, default=243,
                        help="seed for prompt selection before blinding (default: 243)")
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    cases = cases_from(args.paired, args.seed, sample_per_book=args.sample_per_book,
                       selection_seed=args.selection_seed)
    if args.score:
        print(json.dumps(score(args.review, cases), indent=2))
    else:
        check(not args.review.exists(), "review output already exists")
        write_table(args.review, FIELDS, ((case, *texts, "", "", "", "")
                                         for case, (texts, _) in cases.items()))


if __name__ == "__main__":
    main()
