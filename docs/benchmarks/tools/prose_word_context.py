"""Measure preference for matched words with true and reassigned prose contexts."""

import argparse
import ast
import csv
import hashlib
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from prose_update_budget import SAMPLE_SEEDS, SEEDS, WORD, check, write_table

BOUNDARIES = ("trailing-space", "leading-space")
BUDGETS = (4096, 8192)


def read_cases(corpus, reports):
    books = {}
    with (reports / "text-pilot-gutenberg-corpus.tsv").open() as stream:
        for record in csv.DictReader(stream, delimiter="\t"):
            if record["split"] == "test":
                book = record["ebook"]
                raw = (corpus / f"pg{book}.txt").read_bytes()
                check(hashlib.sha256(raw).hexdigest() == record["text_sha256"], f"{book}: wrong corpus")
                books[book] = raw.decode("utf-8")
    cases = defaultdict(dict)
    with (reports / "text-pilot-gutenberg-word-context-cases.tsv").open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            book, offset = row["ebook"], int(row["target_offset"])
            word, alternative = row["book_word"], row["alternative"]
            text = books[book]
            prompt = text[offset - 48:offset]
            check(offset not in cases[book] and len(prompt) == 48 and prompt.endswith(" ") and
                  WORD.match(text, offset)[0] == word and WORD.fullmatch(alternative) and
                  word != alternative and len(word) == len(alternative),
                  f"{book}/{offset}: invalid candidate pair")
            cases[book][offset] = (prompt, word, alternative)
    check(set(cases) == set(books) and all(len(group) == 12 for group in cases.values()),
          "expected twelve cases per book")
    return cases


def prepare(cases, path):
    groups = []
    with path.open("w") as stream:
        for book, group in cases.items():
            for offset, boundary in product(group, BOUNDARIES):
                _, word, alternative = group[offset]
                for prompt, _, _ in group.values():
                    prefix = " " if boundary == "leading-space" else ""
                    prompt = prompt[:-1] if prefix else prompt
                    for candidate in (word, alternative):
                        print(prompt, prefix + candidate, sep="\t", file=stream)
                groups.append((book, offset, boundary, tuple(group)))
    return groups


def score(binary, model, path, groups, run, options=()):
    label, seed = run
    output = subprocess.check_output([binary, "--score-suffixes", model, *options, path], text=True)
    parsed = list(csv.DictReader(output.splitlines(), delimiter="\t"))
    check([int(row["case"]) for row in parsed] == list(range(1, 2 * sum(
        len(offsets) for _, _, _, offsets in groups
    ) + 1)), "unexpected scorer rows")
    data = iter(parsed)
    results = []
    layout = ("prompt_tokens", "suffix_tokens", "suffix_characters")
    for book, target, boundary, offsets in groups:
        distractors = []
        correct = None
        for offset in offsets:
            left, right = next(data), next(data)
            check(all(left[key] == right[key] for key in layout), "unmatched candidate layout")
            book_loss = float(left["nats_per_character"])
            alternative_loss = float(right["nats_per_character"])
            margin = alternative_loss - book_loss
            if offset == target:
                correct = (book_loss, alternative_loss, margin)
            else:
                distractors.append((book_loss, alternative_loss, margin))
        results.append((label, seed, book, target, boundary,
                        *(f"{value:.9f}" for value in correct),
                        *(f"{mean(column):.9f}" for column in zip(*distractors, strict=True)),
                        sum(margin > 0 for _, _, margin in distractors),
                        sum(correct[2] > margin for _, _, margin in distractors), len(distractors)))
    return results


def sample(decoder, model, prompts, run, option="--space-boundary", extra=()):
    label, seed, sample_seed = run
    output = subprocess.check_output(
        [decoder, model, option, f"--sample-seed={sample_seed}", *extra, *prompts], text=True,
    )
    by_prompt = {}
    for row in csv.DictReader(output.splitlines(), delimiter="\t", quoting=csv.QUOTE_NONE):
        prompt = ast.literal_eval(row["prompt"])
        check(row["policy"] == "space-boundary" and prompt not in by_prompt, "unexpected sampling row")
        by_prompt[prompt] = ast.literal_eval(row["continuation"])
    check(by_prompt.keys() == prompts.keys(), "sampling prompts differ")
    results = []
    for prompt, (book, offset, reference) in prompts.items():
        word = WORD.match(by_prompt[prompt].lstrip(" "))
        results.append((label, seed, sample_seed, book, offset, int(
            word is not None and word[0] == reference
        )))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("train_text", type=Path)
    parser.add_argument("compare_decoding", type=Path)
    parser.add_argument("reports", type=Path)
    args = parser.parse_args()

    def archive(run):
        budget, seed = run[:2]
        return args.corpus / f"bpe128-matched-{budget}-{seed}" / "model.nt"

    cases = read_cases(args.corpus, args.reports)
    with TemporaryDirectory() as work:
        path = Path(work) / "cases.tsv"
        groups = prepare(cases, path)
        with ThreadPoolExecutor(max_workers=3) as pool:
            batches = pool.map(
                lambda run: score(args.train_text, archive(run), path, groups, run),
                product(BUDGETS, SEEDS),
            )
            rows = [row for batch in batches for row in batch]
    prompts = {prompt: (book, offset, word) for book, group in cases.items()
               for offset, (prompt, word, _) in group.items()}
    check(len(prompts) == sum(map(len, cases.values())), "duplicate text prompts")
    with ThreadPoolExecutor(max_workers=4) as pool:
        batches = pool.map(
            lambda run: sample(args.compare_decoding, archive(run), prompts, run),
            product(BUDGETS, SEEDS, SAMPLE_SEEDS),
        )
        sampled = [row for batch in batches for row in batch]
    write_table(args.reports / "text-pilot-gutenberg-word-context-sampling.tsv",
                "updates model_seed sample_seed ebook target_offset exact_match".split(), sampled)
    write_table(args.reports / "text-pilot-gutenberg-word-context.tsv", (
        "updates seed ebook target_offset boundary true_book true_alternative true_margin "
        "other_book_mean other_alternative_mean other_margin_mean other_book_wins "
        "true_margin_wins other_contexts"
    ).split(), rows)


if __name__ == "__main__":
    main()
