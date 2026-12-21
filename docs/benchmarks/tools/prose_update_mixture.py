"""Measure validation-selected bigram interpolation at two trained update budgets."""

import argparse
import ast
import csv
import subprocess
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

from prose_long_generation import corpus_for
from prose_update_budget import BOOKS, SEEDS, check, write_table

BUDGETS = (8192, 10240)
VALIDATION = "pg514"
TRAINING = ("pg11", "pg12", "pg76")


def evaluate(args, books, case):
    budget, seed = case
    archive = args.corpus / f"bpe128-matched-{budget}-{seed}" / "model.nt"
    files = {book: args.corpus / f"{book}.txt" for book in (VALIDATION, *TRAINING, *BOOKS)}
    raw = subprocess.check_output(
        [args.train_text, "--mix-bigram", archive, files[VALIDATION],
         *(files[book] for book in TRAINING), "--", *(files[book] for book in BOOKS)],
        text=True,
    )
    # The first excluded token can decode to multiple characters.
    raw_counts = subprocess.check_output(
        [args.train_text, "--evaluate-characters", archive,
         *(files[book] for book in (VALIDATION, *BOOKS))],
        text=True,
    )
    counts = {
        Path(ast.literal_eval(row["document"])).stem:
        (int(row["predicted_tokens"]), int(row["predicted_characters"]))
        for row in csv.DictReader(raw_counts.splitlines(), delimiter="\t", quoting=csv.QUOTE_NONE)
    }
    check(set(counts) == {VALIDATION, *BOOKS}, "wrong character count documents")
    by_book = {book: {} for book in (VALIDATION, *BOOKS)}
    rows = []
    for row in csv.DictReader(raw.splitlines(), delimiter="\t", quoting=csv.QUOTE_NONE):
        path = Path(ast.literal_eval(row["document"]))
        book = path.stem
        split, _ = books[book[2:]]
        weight = float(row["nerva_weight"])
        check(path == files[book] and row["split"] == split and weight not in by_book[book],
              f"{path}: wrong split or duplicate weight")
        loss = float(row["loss"])
        by_book[book][weight] = loss
        tokens, chars = counts[book]
        check(tokens == int(row["predictions"]), f"{path}: character evaluation targets differ")
        rows.append((budget, seed, book, split, weight, tokens, chars, row["loss"],
                     f"{loss * tokens / chars:.9f}"))
    validation = by_book[VALIDATION]
    check(set(validation) == {0.0, 0.25, 0.5, 0.75, 1.0}, "wrong validation grid")
    selected = min(validation, key=lambda value: (validation[value], value))
    for book in BOOKS:
        check(set(by_book[book]) == {0.0, selected, 1.0}, f"{book}: wrong test arms")
    return [(*row, int(row[4] == selected)) for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("train_text", type=Path)
    parser.add_argument("reports", type=Path)
    args = parser.parse_args()
    books = corpus_for(args.corpus, args.reports)
    with ThreadPoolExecutor(max_workers=5) as pool:
        rows = [row for batch in pool.map(
            lambda case: evaluate(args, books, case), product(BUDGETS, SEEDS)
        ) for row in batch]
    loss_table = args.reports / "text-pilot-gutenberg-10240-loss.tsv"
    with loss_table.open() as stream:
        reference = {(int(row["updates"]), int(row["model_seed"]), row["book"]): row
                     for row in csv.DictReader(stream, delimiter="\t")}
    for budget, seed, book, split, weight, tokens, chars, loss, *_ in rows:
        if split != "test":
            continue
        expected = reference[budget, seed, book]
        check((tokens, chars) == (int(expected["predicted_tokens"]),
                                  int(expected["predicted_characters"])), "target count differs")
        if weight in (0.0, 1.0):
            endpoint = "bigram" if weight == 0.0 else "nerva"
            check(abs(float(loss) - float(expected[f"{endpoint}_nats_per_token"])) <= 1e-6,
                  f"{budget}/{seed}/{book}: {endpoint} loss differs")
    write_table(args.reports / "text-pilot-gutenberg-10240-mixture.tsv",
                ("updates seed book split nerva_weight predicted_tokens predicted_characters "
                 "nats_per_token nats_per_character validation_selected").split(), rows)
    for budget in BUDGETS:
        test = [row for row in rows if row[0] == budget and row[3] == "test"]
        print(budget, *(f"{mean(float(row[8]) for row in test if select(row)):.6f}"
                        for select in (lambda row: row[4] == 0.0, lambda row: row[-1],
                                       lambda row: row[4] == 1.0)))


if __name__ == "__main__":
    main()
