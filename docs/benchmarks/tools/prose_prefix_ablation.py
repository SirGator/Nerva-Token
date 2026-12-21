"""Evaluate paired warm- and cold-prefix training on the pinned prose corpus."""

import argparse
import ast
import csv
import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from prose_update_budget import SAMPLE_SEEDS, SEEDS, check, metric, write_table
from prose_word_context import prepare, read_cases, sample, score

ARMS = ("original", "cold", "warm")
DOCUMENTS = ("pg514", "pg55", "pg16")


def evaluate(binary, corpus, model, run):
    arm, seed = run
    check(model.is_file(), f"missing model {model}")
    if arm == "original":
        log = (corpus / f"bpe128-matched-8192-{seed}.log").read_text()
        elapsed = "0"
    else:
        log = (corpus / f"bpe128-prefix-{arm}-{seed}.log").read_text()
        original = (corpus / f"bpe128-matched-8192-{seed}.log").read_text()
        check(metric(log, "resumed_after_update") == "8192" and
              metric(log, "validation_before") == metric(original, "validation_after") and
              "update=8704 " in log and
              "training_context=24 batch_size=4 predictions_per_update=96" in log and
              f"prefix_ablation={arm.capitalize()} sampled_context=48 prefix_tokens=24" in log,
              f"{arm}/{seed}: training comparison mismatched")
        elapsed = metric(log, "train_seconds")
    rows = []
    for context in (24, 48):
        paths = [corpus / f"{book}.txt" for book in DOCUMENTS]
        output = subprocess.check_output(
            [binary, "--evaluate-characters", model, f"--context={context}", *paths], text=True,
        )
        parsed = list(csv.DictReader(output.splitlines(), delimiter="\t", quoting=csv.QUOTE_NONE))
        check([Path(ast.literal_eval(row["document"])) for row in parsed] == paths,
              "wrong evaluation documents")
        for book, row in zip(DOCUMENTS, parsed, strict=True):
            rows.append((arm, seed, context, book, row["predicted_tokens"], row["predicted_characters"],
                         row["nats_per_token"], row["nats_per_character"], elapsed))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("train_text", type=Path)
    parser.add_argument("compare_decoding", type=Path)
    parser.add_argument("reports", type=Path)
    args = parser.parse_args()

    def archive(run):
        arm, seed = run[:2]
        stem = f"bpe128-matched-8192-{seed}" if arm == "original" else f"bpe128-prefix-{arm}-{seed}"
        return args.corpus / stem / "model.nt"

    with (args.reports / "text-pilot-gutenberg-corpus.tsv").open() as stream:
        for record in csv.DictReader(stream, delimiter="\t"):
            book = args.corpus / f'pg{record["ebook"]}.txt'
            check(hashlib.sha256(book.read_bytes()).hexdigest() == record["text_sha256"],
                  f"{book}: wrong corpus")
    cases = read_cases(args.corpus, args.reports)
    prompts = {prompt: (book, offset, word) for book, group in cases.items()
               for offset, (prompt, word, _) in group.items()}
    check(len(prompts) == 24, "unexpected prompt count")
    runs = list(product(ARMS, SEEDS))
    with TemporaryDirectory() as work, ThreadPoolExecutor(max_workers=5) as pool:
        path = Path(work) / "cases.tsv"
        groups = prepare(cases, path)
        evaluations = pool.map(lambda run: evaluate(args.train_text, args.corpus, archive(run), run), runs)
        losses = [row for batch in evaluations for row in batch]
        counts = {}
        for _, _, _, book, tokens, chars, *_ in losses:
            count = tokens, chars
            check(counts.setdefault(book, count) == count, "evaluation target counts differ")
        comparisons = pool.map(lambda run: score(args.train_text, archive(run), path, groups, run), runs)
        words = [row for batch in comparisons for row in batch]
        generations = pool.map(
            lambda run: sample(args.compare_decoding, archive(run), prompts, run),
            product(ARMS, SEEDS, SAMPLE_SEEDS),
        )
        sampled = [row for batch in generations for row in batch]
    prefix = "text-pilot-gutenberg-prefix"
    write_table(args.reports / f"{prefix}-loss.tsv",
                ("arm seed context book predicted_tokens predicted_characters nats_per_token "
                 "nats_per_character additional_training_seconds").split(), losses)
    write_table(args.reports / f"{prefix}-word.tsv",
                ("arm seed ebook target_offset boundary true_book true_alternative true_margin "
                 "other_book_mean other_alternative_mean other_margin_mean other_book_wins "
                 "true_margin_wins other_contexts").split(), words)
    write_table(args.reports / f"{prefix}-sampling.tsv",
                "arm model_seed sample_seed ebook target_offset exact_match".split(), sampled)


if __name__ == "__main__":
    main()
