"""Measure fitted multiscale readouts on the pinned Gutenberg comparison."""

import argparse
import ast
import csv
import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from prose_update_budget import SAMPLE_SEEDS, SEEDS, check, write_table
from prose_word_context import prepare, read_cases, sample, score

DOCUMENTS = ("pg514", "pg55", "pg16")
SAMPLING_ARMS = ("original", "zero", "memory")
ARMS = (*SAMPLING_ARMS, "ablated")


def identity(corpus, run):
    arm, seed = run[:2]
    if arm == "original":
        return corpus / f"bpe128-matched-8192-{seed}" / "model.nt", ()
    if arm in ("slow95", "cap97"):
        return corpus / f"bpe128-memory-{arm}-{seed}.nt", ("--archived-readout",)
    mix = "0" if arm in ("zero", "attention-zero", "associative-zero") else "0.15"
    if arm in ("attention", "attention-zero", "attention-ablated"):
        option = "--archived-backbone" if arm == "attention-ablated" else "--archived-readout"
        return corpus / f"bpe128-attention-{mix}-{seed}.nt", (option,)
    if arm in ("associative", "associative-zero", "associative-ablated"):
        option = "--archived-backbone" if arm == "associative-ablated" else "--archived-readout"
        return corpus / f"bpe128-associative-{mix}-{seed}.nt", (option,)
    option = "--archived-backbone" if arm == "ablated" else "--archived-readout"
    return corpus / f"bpe128-memory-{mix}-{seed}.nt", (option,)


def evaluate(binary, corpus, run):
    arm, seed = run
    model, options = identity(corpus, run)
    documents = [corpus / f"{book}.txt" for book in DOCUMENTS]
    rows = []
    train = {}
    if arm in (
        "zero", "memory", "slow95", "cap97", "attention", "attention-zero", "associative", "associative-zero",
    ):
        with model.with_suffix(".tsv").open() as stream:
            for row in csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE):
                train[Path(ast.literal_eval(row["document"])).stem] = row
        check(set(train) == set(DOCUMENTS) and all(
            float(row["mix"]) == (0.0 if arm in ("zero", "attention-zero", "associative-zero") else 0.15) for row in train.values()
        ), f"{model}: fitted configuration differs")
        log = model.with_suffix(".log").read_text()
        if arm in ("attention", "attention-zero"):
            setting = f"attention_window=24 mix={train['pg514']['mix']}\n"
        elif arm in ("associative", "associative-zero"):
            setting = "retention_lr=0.01 initial_retention=0.95\n"
            check("associative_rule=delta key_block=16 " in log, f"{model}: associative settings differ")
        else:
            setting = "retention_lr=0.01\n"
        check(setting in log and "update=256 " in log, f"{model}: fit schedule differs")
    for context in (24, 48):
        raw = subprocess.check_output(
            [binary, "--evaluate-characters", model, *options, f"--context={context}", *documents],
            text=True,
        )
        parsed = list(csv.DictReader(raw.splitlines(), delimiter="\t", quoting=csv.QUOTE_NONE))
        check([Path(ast.literal_eval(row["document"])) for row in parsed] == documents,
              f"{model}: wrong evaluation documents")
        for book, row in zip(DOCUMENTS, parsed, strict=True):
            stored = train.get(book)
            if stored is not None and context == 24:
                check(row["nats_per_token"] == stored["loss"] and
                      row["predicted_tokens"] == stored["predictions"], f"{model}: fit/export loss differs")
            rows.append((arm, seed, context, book, row["predicted_tokens"], row["predicted_characters"],
                         row["nats_per_token"], row["nats_per_character"],
                         stored["fast"] if stored else "-", stored["slow"] if stored else "-"))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("train_text", type=Path)
    parser.add_argument("compare_decoding", type=Path)
    parser.add_argument("reports", type=Path)
    args = parser.parse_args()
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
        losses = [row for batch in pool.map(
            lambda run: evaluate(args.train_text, args.corpus, run), runs) for row in batch]
        counts = {}
        for _, _, _, book, tokens, chars, *_ in losses:
            check(counts.setdefault(book, (tokens, chars)) == (tokens, chars), "target counts differ")

        def compare(run):
            model, options = identity(args.corpus, run)
            return score(args.train_text, model, path, groups, run, options)

        words = [row for batch in pool.map(compare, runs) for row in batch]

        def generate(run):
            model, options = identity(args.corpus, run)
            option = "--archived-space-boundary" if options else "--space-boundary"
            return sample(args.compare_decoding, model, prompts, run, option)

        sampled = [row for batch in pool.map(generate, product(SAMPLING_ARMS, SEEDS, SAMPLE_SEEDS))
                   for row in batch]
    prefix = "text-pilot-gutenberg-memory"
    write_table(args.reports / f"{prefix}-loss.tsv",
                ("arm seed context book predicted_tokens predicted_characters nats_per_token "
                 "nats_per_character fast_retention slow_retention").split(), losses)
    write_table(args.reports / f"{prefix}-word.tsv",
                ("arm seed ebook target_offset boundary true_book true_alternative true_margin "
                 "other_book_mean other_alternative_mean other_margin_mean other_book_wins "
                 "true_margin_wins other_contexts").split(), words)
    write_table(args.reports / f"{prefix}-sampling.tsv",
                "arm model_seed sample_seed ebook target_offset exact_match".split(), sampled)


if __name__ == "__main__":
    main()
