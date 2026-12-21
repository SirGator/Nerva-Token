"""Measure validation and test loss as the evaluation reset interval grows."""

import argparse
import ast
import csv
import subprocess
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

from prose_long_generation import corpus_for
from prose_memory_readout import DOCUMENTS, identity
from prose_slow_retention import prior
from prose_update_budget import SEEDS, check, write_table

REPORTS = {
    "attention-zero": "attention-control-loss",
    "attention": "fitted-attention-loss",
    "associative": "fitted-associative-loss",
    "memory": "memory-loss",
}
CONTEXTS = (24, 48, 96, 192)


def evaluate(binary, corpus, case):
    arm, seed, _ = case
    archive, options = identity(corpus, (arm, seed))
    return evaluate_archive(binary, corpus, case, archive, options)


def evaluate_archive(binary, corpus, case, archive, options):
    _, _, context = case
    books = [corpus / f"{book}.txt" for book in DOCUMENTS]
    output = subprocess.check_output(
        [binary, "--evaluate-characters", archive, *options, f"--context={context}", *books],
        text=True,
    )
    rows = list(csv.DictReader(output.splitlines(), delimiter="\t", quoting=csv.QUOTE_NONE))
    check([Path(ast.literal_eval(row["document"])) for row in rows] == books,
          "unexpected evaluation books")
    return [
        (*case, book.stem, int(row["predicted_tokens"]), int(row["predicted_characters"]),
         row["nats_per_token"], row["nats_per_character"])
        for book, row in zip(books, rows, strict=True)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("train_text", type=Path)
    parser.add_argument("reports", type=Path)
    args = parser.parse_args()
    books = corpus_for(args.corpus, args.reports)
    cases = list(product(REPORTS, SEEDS, CONTEXTS))
    with ThreadPoolExecutor(max_workers=5) as pool:
        rows = [row for batch in pool.map(
            lambda case: evaluate(args.train_text, args.corpus, case), cases
        ) for row in batch]
    reference = {
        (arm, int(row["seed"]), int(row["context"]), row["book"]): row
        for arm, report in REPORTS.items() for row in prior(args.reports, report, arm)
    }
    counts = {}
    for arm, seed, context, book, tokens, characters, loss, per_character in rows:
        if context in (24, 48):
            previous = reference[arm, seed, context, book]
            check(abs(float(loss) - float(previous["nats_per_token"])) <= 1e-8 and
                  abs(float(per_character) - float(previous["nats_per_character"])) <= 1e-8,
                  f"{arm}/{seed}/{context}/{book}: published loss differs")
        check(counts.setdefault(book, (tokens, characters)) == (tokens, characters),
              f"{book}: evaluation targets changed")
    write_table(args.reports / "text-pilot-gutenberg-context-length.tsv",
                ("arm seed context book predicted_tokens predicted_characters "
                 "nats_per_token nats_per_character").split(), rows)
    for arm, context, split in product(REPORTS, CONTEXTS, ("validation", "test")):
        values = [float(score) for name, _, size, book, _, _, _, score in rows
                  if name == arm and size == context and books[book[2:]][0] == split]
        print(arm, context, split, f"{mean(values):.6f}")


if __name__ == "__main__":
    main()
