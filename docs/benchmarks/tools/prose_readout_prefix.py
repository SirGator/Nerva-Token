"""Evaluate readouts trained on matched suffixes with or without a warm prefix."""

import argparse
import ast
import csv
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

from prose_context_length import evaluate_archive
from prose_long_generation import corpus_for
from prose_update_budget import SEEDS, check, metric, write_table

ARMS = ("attention-cold", "attention-warm", "associative-cold", "associative-warm")
CONTEXTS = (24, 48, 192)


def evaluate(args, case):
    arm, seed, context = case
    archive = args.fits / f"{arm}-{seed}.nt"
    raw = archive.with_suffix(".log").read_text()
    prefix = arm.split("-")[1].title()
    check(f"prefix_ablation={prefix} sampled_context=48 prefix_tokens=24 "
          "predictions_per_update=96" in raw and "update=256 " in raw,
          f"{archive}: unexpected training budget")
    if arm.startswith("attention"):
        check("attention_window=24 mix=0.15" in raw, f"{archive}: attention readout differs")
    else:
        check("associative_rule=delta key_block=16 " in raw and
              "retention_lr=0.01 initial_retention=0.95" in raw,
              f"{archive}: associative readout differs")
    rows = evaluate_archive(args.train_text, args.corpus, case, archive, ("--archived-readout",))
    with archive.with_suffix(".tsv").open() as stream:
        fit = {Path(ast.literal_eval(row["document"])).stem: row
               for row in csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)}
    for _, _, _, book, tokens, _, loss, *_ in rows:
        check(float(fit[book]["mix"]) == 0.15 and int(fit[book]["predictions"]) == tokens,
              f"{archive}/{book}: fit evaluation differs")
        if context == 24:
            check(fit[book]["loss"] == loss, f"{archive}/{book}: export loss differs")
    return [(*row, fit[row[3]]["slow"], metric(raw, "train_seconds")) for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("fits", type=Path)
    parser.add_argument("train_text", type=Path)
    parser.add_argument("reports", type=Path)
    args = parser.parse_args()
    books = corpus_for(args.corpus, args.reports)
    cases = list(product(ARMS, SEEDS, CONTEXTS))
    with ThreadPoolExecutor(max_workers=5) as pool:
        rows = [row for batch in pool.map(lambda case: evaluate(args, case), cases) for row in batch]
    counts = {}
    for _, _, _, book, tokens, characters, *_ in rows:
        check(counts.setdefault(book, (tokens, characters)) == (tokens, characters),
              f"{book}: evaluation targets changed")
    write_table(args.reports / "text-pilot-gutenberg-readout-prefix.tsv",
                ("arm seed context book predicted_tokens predicted_characters nats_per_token "
                 "nats_per_character retention train_seconds").split(), rows)
    for arm, context, split in product(ARMS, CONTEXTS, ("validation", "test")):
        scores = [float(row[7]) for row in rows if row[0] == arm and row[2] == context
                  and books[row[3][2:]][0] == split]
        print(arm, context, split, f"{mean(scores):.6f}")


if __name__ == "__main__":
    main()
