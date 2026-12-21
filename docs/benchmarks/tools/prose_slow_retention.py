"""Evaluate a fitted readout arm against the pinned prose targets."""

import argparse
import csv
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

from prose_context_swaps import FIELDS, evaluate as context_swaps
from prose_long_generation import corpus_for, get_prompts
from prose_memory_readout import evaluate
from prose_repetition_control import HEADER, first_words, generate_split, totals
from prose_update_budget import SEEDS, check, write_table

ARM_REPORTS = {
    "slow95": "slow-retention", "cap97": "capped-retention",
    "attention": "fitted-attention", "attention-zero": "attention-control",
    "attention-ablated": "attention-ablated",
    "associative": "fitted-associative", "associative-zero": "associative-control",
    "associative-ablated": "associative-ablated",
}


def prior(reports, name, arm):
    with (reports / f"text-pilot-gutenberg-{name}.tsv").open() as stream:
        return [row for row in csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
                if row["arm"] == arm]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("train_text", type=Path)
    parser.add_argument("compare_decoding", type=Path)
    parser.add_argument("reports", type=Path)
    parser.add_argument("--arm", choices=ARM_REPORTS, default="slow95")
    args = parser.parse_args()
    arm = args.arm
    books = corpus_for(args.corpus, args.reports)
    paths = [args.corpus / f"pg{book}.txt" for book, (split, _) in books.items() if split == "test"]
    runs = list(product((arm,), SEEDS))
    with ThreadPoolExecutor(max_workers=5) as pool:
        losses = [row for batch in pool.map(
            lambda run: evaluate(args.train_text, args.corpus, run), runs) for row in batch]
        swaps = list(pool.map(lambda run: context_swaps(args.train_text, args.corpus, paths, run), runs))

    counts = {(int(row["seed"]), row["context"], row["book"]):
              (row["predicted_tokens"], row["predicted_characters"])
              for row in prior(args.reports, "memory-loss", "memory")}
    for _, seed, context, book, tokens, chars, *_ in losses:
        check(counts[seed, str(context), book] == (tokens, chars), "prediction targets differ")

    source = defaultdict(set)
    for row in prior(args.reports, "context-swaps", "memory"):
        source[int(row["seed"])].add((row["book"], *(int(row[field]) for field in FIELDS)))
    margins = []
    for (_, seed), rows in zip(runs, swaps, strict=True):
        check({row[:-2] for row in rows} == source[seed], "context pairs differ")
        margins.extend((arm, seed, *row, f"{float(row[-1]) - float(row[-2]):.9f}") for row in rows)

    lexicon = {word for split, text in books.values() if split == "train"
               for word in re.findall("[a-z]+", text)}
    penalties = ("1", "1.4")
    if not arm.endswith("-ablated"):
        generated = generate_split(args, "test", get_prompts(books), lexicon, penalties, (arm,))
        words = first_words(args, penalties, (arm,))
        write_table(args.reports / f"text-pilot-gutenberg-{ARM_REPORTS[arm]}-generation.tsv",
                    HEADER, generated)
        write_table(args.reports / f"text-pilot-gutenberg-{ARM_REPORTS[arm]}-first-word.tsv",
                    "penalty arm model_seed sample_seed ebook target_offset exact_match".split(), words)
        for penalty in penalties:
            print("generation", penalty, totals([row for row in generated if row[1] == penalty]))
            hits = [row[-1] for row in words if row[0] == penalty]
            print("first words", penalty, f"{sum(hits)}/{len(hits)}")
    prefix = f"text-pilot-gutenberg-{ARM_REPORTS[arm]}"
    write_table(args.reports / f"{prefix}-loss.tsv",
                ("arm seed context book predicted_tokens predicted_characters nats_per_token "
                 "nats_per_character fast_retention slow_retention").split(), losses)
    write_table(args.reports / f"{prefix}-context.tsv",
                ("arm", "seed", "book", *FIELDS, "true_loss", "swapped_loss", "margin"), margins)
    for context in (24, 48):
        for split in ("validation", "test"):
            selected = [float(row[7]) for row in losses
                        if row[2] == context and books[row[3][2:]][0] == split]
            print("loss", context, split, mean(selected))
        for horizon in (4, 16):
            selected = [float(row[-1]) for row in margins if row[5] == context and row[7] == horizon]
            print("margin", context, horizon, mean(selected), sum(value > 0 for value in selected))


if __name__ == "__main__":
    main()
