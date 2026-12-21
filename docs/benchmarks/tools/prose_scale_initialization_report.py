"""Audit width-scaled head training and evaluate the longer Small continuation."""

import argparse
import csv
import hashlib
import re
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

from prose_prompt_length import prompts_for, sample_archive
from prose_scale_report import NERVA_TEST
from prose_update_budget import SAMPLE_SEEDS, check, metric, write_table
from prose_word_context import read_cases

RUNS = (
    ("small-gpu-128-17", "Small", 994464, 128, False),
    ("small-cpu-512-17", "Small", 994464, 512, False),
    ("medium-gpu-head002-17", "Medium", 5001712, 16, False),
    ("medium-scaled-head-17", "Medium", 5001712, 16, True),
    ("large-gpu-head002-17", "Large", 20002992, 1, False),
    ("large-scaled-head-17", "Large", 20002992, 4, True),
)


def load_corpus(corpus, reports):
    books = {}
    with (reports / "text-pilot-gutenberg-scale-corpus.tsv").open() as stream:
        for record in csv.DictReader(stream, delimiter="\t"):
            book = record["ebook"]
            raw = (corpus / f"pg{book}.txt").read_bytes()
            check(hashlib.sha256(raw).hexdigest() == record["text_sha256"], f"{book}: wrong corpus")
            books[book] = record["split"], raw.decode("utf-8")
    return books


def audit(corpus):
    training, tests, artifacts = [], [], []
    expected = {}
    medium_reference = {}
    for run, size, parameters, updates, scaled in RUNS:
        log = (corpus / f"{run}.log").read_text()
        check("vocab=4096 train_tokens=1181065 " in log and "training_context=256 " in log
              and f"synapses_embedding_head={parameters} " in log
              and f"update={updates} " in log, f"{run}: wrong training settings")
        check(("head_init_reference_width=119" in log) == scaled, f"{run}: initialization differs")
        training.append((run, size, parameters, updates, int(scaled),
                         metric(log, "validation_before"), metric(log, "validation_after"),
                         metric(log, "train_seconds")))
        if size in ("Small", "Medium"):
            reference_parameters = 994384 if size == "Small" else 5001536
            check(f"transformer_parameters={reference_parameters} " in log,
                  f"{run}: Transformer parameter count differs")
            documents = NERVA_TEST.findall(log)
            check([Path(row[0]).stem for row in documents] == ["pg55", "pg16"],
                  f"{run}: incomplete matched comparison")
            for path, tokens, nerva, transformer, bigram in documents:
                book = Path(path).stem
                check(expected.setdefault(book, (tokens, bigram)) == (tokens, bigram),
                      f"{run}: test target counts or bigram changed")
                if size == "Medium":
                    check(medium_reference.setdefault(book, transformer) == transformer,
                          f"{run}: matched Medium Transformer did not replay")
                tests.append((run, book, tokens, nerva, transformer, bigram))
        for filename in ("model.nt", "training.nt"):
            file = corpus / run / filename
            with file.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            artifacts.append((run, filename, file.stat().st_size, digest))
    return training, tests, artifacts


def generate(args, models):
    books = load_corpus(args.corpus, args.reports)
    cases = read_cases(args.corpus, args.reports)
    prompts = {key: pair for key, pair in prompts_for(books, cases).items() if key[2] == 48}
    lexicon = {word for split, text in books.values() if split == "train"
               for word in re.findall("[a-z]+", text)}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        return [row for batch in pool.map(
            lambda case: sample_archive(
                args.nerva_token, models[case[0]], (),
                prompts, lexicon, (case[0], args.generation_seed, case[1]),
            ),
            product(models, SAMPLE_SEEDS),
        ) for row in batch]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("reports", type=Path)
    parser.add_argument("--nerva-token", type=Path)
    parser.add_argument("--generation-model", nargs=2, action="append", metavar=("LABEL", "ARCHIVE"))
    parser.add_argument("--generation-output", type=Path)
    parser.add_argument("--generation-seed", type=int, default=17)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if args.generation_model:
        if args.nerva_token is None or args.generation_output is None:
            parser.error("--generation-model requires --nerva-token and --generation-output")
        models = {label: Path(path) for label, path in args.generation_model}
        if len(models) != len(args.generation_model):
            parser.error("generation model labels must be unique")
        write_generation(args, models, args.generation_output)
        return
    training, tests, artifacts = audit(args.corpus)
    prefix = "text-pilot-gutenberg-scale-initialization"
    write_table(args.reports / f"{prefix}-training.tsv",
                ("run size parameters updates width_scaled validation_before validation_after "
                 "segment_train_seconds").split(), training)
    write_table(args.reports / f"{prefix}-test.tsv",
                "run book predictions nerva_nats_per_token transformer_nats_per_token bigram_nats_per_token".split(),
                tests)
    write_table(args.reports / f"{prefix}-artifacts.tsv", "run archive bytes sha256".split(), artifacts)
    if args.nerva_token is not None:
        models = {run: args.corpus / run / "model.nt"
                  for run in ("small-gpu-128-17", "small-cpu-512-17")}
        write_generation(args, models, args.reports / f"{prefix}-generation.tsv")


def write_generation(args, models, output):
    rows = generate(args, models)
    write_table(output,
                ("arm seed sample_seed ebook target_offset prompt_characters target_word "
                 "first_word exact_match repeated_4grams total_4grams max_4gram_count "
                 "complete_words known_words unique_known_words continuation_prefix").split(), rows)
    for arm in models:
        group = [row for row in rows if row[0] == arm]
        print(arm, "first words", sum(row[8] for row in group), len(group),
              "repeats", sum(row[9] for row in group), sum(row[10] for row in group))


if __name__ == "__main__":
    main()
