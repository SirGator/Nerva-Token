"""Measure causal prompt sensitivity with a shared two-token boundary."""

import argparse
import ast
import csv
import math
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

from associative_write_fit import RULES, TEST
from prose_long_generation import corpus_for
from prose_memory_readout import ARMS, identity
from prose_update_budget import SEEDS, check, write_table

FIELDS = ("target_cut", "other_cut", "prefix_tokens", "matched_tail", "target_tokens")


def evaluate(binary, corpus, paths, run):
    model, options = identity(corpus, run)
    return evaluate_archive(binary, paths, model, options)


def evaluate_archive(binary, paths, model, options):
    raw = subprocess.check_output(
        [binary, "--score-context-swaps", model, *options, *paths], text=True,
    )
    rows = []
    for row in csv.DictReader(raw.splitlines(), delimiter="\t", quoting=csv.QUOTE_NONE):
        path = Path(ast.literal_eval(row["document"]))
        check(path in paths, f"unexpected document {path}")
        fields = [int(row[field]) for field in FIELDS]
        losses = (row["true_loss"], row["swapped_loss"])
        check(all(math.isfinite(float(loss)) and float(loss) >= 0 for loss in losses),
              f"{path}: invalid swap losses")
        rows.append((path.stem, *fields, *losses))
    keys = [row[:-2] for row in rows]
    check(len(set(keys)) == len(keys), "duplicate swap probe")
    check(set(key[0] for key in keys) == {path.stem for path in paths}, "missing test document")
    keyset = set(keys)
    for book, left, right, prefix, tail, target in keys:
        check((book, right, left, prefix, tail, target) in keyset and tail == 2
              and abs(left - right) >= 48 + 16 and prefix in (24, 48) and target in (4, 16)
              and all((book, left, right, p, tail, t) in keyset for p, t in product((24, 48), (4, 16))),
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
    parser.add_argument("--associative-fits", nargs=2, type=Path, metavar=("AFTER", "BEFORE"),
                        help="compare the archived read orders from associative_write_fit.py")
    args = parser.parse_args()
    if args.associative_fits:
        paths = [args.corpus / book for book in TEST]
        fits = dict(zip(("after", "before"), args.associative_fits, strict=True))
        runs = [(f"{order}-{rule}", seed) for order, rule, seed in product(fits, RULES, SEEDS)]
        models = [(fits[order] / f"{seed}-{rule}.nt", ("--archived-readout",))
                  for order, rule, seed in product(fits, RULES, SEEDS)]
        stem = "text-pilot-associative-context-swaps"
    else:
        books = corpus_for(args.corpus, args.reports)
        paths = [args.corpus / f"pg{book}.txt" for book, (split, _) in books.items() if split == "test"]
        runs = list(product(ARMS, SEEDS))
        models = [identity(args.corpus, run) for run in runs]
        stem = "text-pilot-gutenberg-context-swaps"
    with ThreadPoolExecutor(max_workers=5) as pool:
        batches = list(pool.map(lambda model: evaluate_archive(args.train_text, paths, *model), models))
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
    write_table(args.reports / f"{stem}.tsv",
                ("arm", "seed", "book", *FIELDS, "true_loss", "swapped_loss", "margin"), results)
    summary = [(*key, len(values), f"{mean(values):.9f}", sum(value > 0 for value in values))
               for key, values in margins.items()]
    if args.associative_fits:
        write_table(args.reports / f"{stem}-summary.tsv",
                    ("arm", "seed", "prefix_tokens", "target_tokens", "cases", "mean_margin", "positive"),
                    summary)
    for row in summary:
        print(*row)


if __name__ == "__main__":
    main()
