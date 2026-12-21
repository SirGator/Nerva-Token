"""Measure causal prompt sensitivity with a shared two-token boundary."""

import argparse
import ast
import csv
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

from prose_long_generation import corpus_for
from prose_memory_readout import ARMS, identity
from prose_update_budget import SEEDS, check, write_table

FIELDS = ("target_cut", "other_cut", "prefix_tokens", "matched_tail", "target_tokens")


def evaluate(binary, corpus, paths, run):
    model, options = identity(corpus, run)
    raw = subprocess.check_output(
        [binary, "--score-context-swaps", model, *options, *paths], text=True,
    )
    rows = []
    for row in csv.DictReader(raw.splitlines(), delimiter="\t", quoting=csv.QUOTE_NONE):
        path = Path(ast.literal_eval(row["document"]))
        check(path in paths, f"unexpected document {path}")
        fields = [int(row[field]) for field in FIELDS]
        rows.append((path.stem, *fields, row["true_loss"], row["swapped_loss"]))
    keys = [row[:-2] for row in rows]
    check(len(set(keys)) == len(keys), "duplicate swap probe")
    check(set(key[0] for key in keys) == {path.stem for path in paths}, "missing test document")
    keyset = set(keys)
    for book, left, right, prefix, tail, target in keys:
        check((book, right, left, prefix, tail, target) in keyset and tail == 2 and
              abs(left - right) >= 48 + 16,
              "unbalanced or overlapping swap")
    endpoints = defaultdict(set)
    pairs = {(book, min(left, right), max(left, right))
             for book, left, right, *_ in keys}
    for book, left, right in pairs:
        blocks = {left // 96, right // 96}
        check(len(blocks) == 2 and endpoints[book].isdisjoint(blocks), "context blocks reused")
        endpoints[book].update(blocks)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("train_text", type=Path)
    parser.add_argument("reports", type=Path)
    args = parser.parse_args()
    books = corpus_for(args.corpus, args.reports)
    paths = [args.corpus / f"pg{book}.txt" for book, (split, _) in books.items() if split == "test"]
    runs = list(product(ARMS, SEEDS))
    with ThreadPoolExecutor(max_workers=5) as pool:
        batches = list(pool.map(lambda run: evaluate(args.train_text, args.corpus, paths, run), runs))
    reference = [row[:-2] for row in batches[0]]
    results = []
    margins = defaultdict(list)
    for (arm, seed), rows in zip(runs, batches, strict=True):
        check([row[:-2] for row in rows] == reference, "case selection differs across archives")
        for book, left, right, prefix, tail, target, true, swapped in rows:
            margin = float(swapped) - float(true)
            results.append((arm, seed, book, left, right, prefix, tail, target,
                            true, swapped, f"{margin:.9f}"))
            margins[arm, seed, prefix, target].append(margin)
    write_table(args.reports / "text-pilot-gutenberg-context-swaps.tsv",
                ("arm", "seed", "book", *FIELDS, "true_loss", "swapped_loss", "margin"), results)
    for key, values in margins.items():
        print(*key, len(values), f"{mean(values):.6f}", sum(value > 0 for value in values))


if __name__ == "__main__":
    main()
