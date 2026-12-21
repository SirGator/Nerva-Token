"""Measure bounded free continuations with and without the trained memory readout."""

import argparse
import ast
import csv
import hashlib
import re
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

from prose_memory_readout import ARMS, identity
from prose_update_budget import SAMPLE_SEEDS, SEEDS, check, write_table

HORIZONS = (64, 256)


def corpus_for(corpus, reports, manifest="text-pilot-gutenberg-corpus.tsv"):
    books = {}
    with (reports / manifest).open() as stream:
        for record in csv.DictReader(stream, delimiter="\t"):
            book = record["ebook"]
            raw = (corpus / f"pg{book}.txt").read_bytes()
            check(hashlib.sha256(raw).hexdigest() == record["text_sha256"], f"{book}: wrong corpus")
            books[book] = record["split"], raw.decode("utf-8")
    return books


def get_prompts(books):
    prompts = {}
    development = [text for split, text in books.values() if split != "test"]
    for book, (split, text) in books.items():
        if split != "test":
            continue
        for partition, divisor, positions in (
            ("previous", 6, range(1, 6)),
            ("new", 12, range(1, 11, 2)),
        ):
            for index in positions:
                offset = len(text) * index // divisor
                prompt = text[offset:offset + 24]
                check(len(prompt) == 24 and not any(prompt in doc for doc in development)
                      and prompt not in prompts, f"{book}/{offset}: overlapping or duplicate prompt")
                prompts[prompt] = (partition, book, offset)
    check(len(prompts) == 20, "expected twenty prompts")
    return prompts


def metrics(text, lexicon):
    grams = Counter(text[index:index + 4] for index in range(len(text) - 3))
    complete = re.split("[^a-z]+", text)[1:-1]
    known = [word for word in complete if word in lexicon]
    return (len(text) - 3 - len(grams), len(text) - 3, max(grams.values()),
            len(complete), len(known), len(set(known)))


def generate(decoder, corpus, prompts, lexicon, run, repetition=None):
    arm, seed, sample_seed = run
    model, _ = identity(corpus, run)
    option, selected = {
        "original": ("--memory-mix=0", "backbone"),
        "zero": ("--archived-readout", "archived"),
        "memory": ("--archived-readout", "archived"),
        "slow95": ("--archived-readout", "archived"),
        "cap97": ("--archived-readout", "archived"),
        "attention": ("--archived-readout", "archived"),
        "attention-zero": ("--archived-readout", "archived"),
        "associative": ("--archived-readout", "archived"),
        "associative-zero": ("--archived-readout", "archived"),
        "ablated": ("--archived-backbone", "archived-backbone"),
    }[arm]
    penalty = [] if repetition is None else [f"--repetition-penalty={repetition}"]
    raw = subprocess.check_output(
        [decoder, model, option, f"--sample-seed={sample_seed}",
         f"--characters={max(HORIZONS)}", *penalty, *prompts], text=True,
    )
    controls = {}
    chosen = {}
    for row in csv.DictReader(raw.splitlines(), delimiter="\t", quoting=csv.QUOTE_NONE):
        prompt = ast.literal_eval(row["prompt"])
        continuation = ast.literal_eval(row["continuation"])
        stats = metrics(continuation, lexicon)
        check(len(continuation) == max(HORIZONS) and stats[:2] ==
              (int(row["repeated_4grams"]), int(row["total_4grams"])), "decoding counts differ")
        table = chosen if row["policy"] == selected else controls
        check(prompt not in table, "duplicate decoder row")
        table[prompt] = continuation
    check(chosen.keys() == prompts.keys(), "wrong prompts")
    check(controls == (chosen if arm == "original" else {}), "zero-mix control differs")
    rows = []
    for prompt, (partition, book, offset) in prompts.items():
        for horizon in HORIZONS:
            text = chosen[prompt][:horizon]
            rows.append((arm, seed, sample_seed, partition, book, offset, horizon,
                         *metrics(text, lexicon), repr(text)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("compare_decoding", type=Path)
    parser.add_argument("reports", type=Path)
    args = parser.parse_args()
    books = corpus_for(args.corpus, args.reports)
    prompts = get_prompts(books)
    lexicon = {word for split, text in books.values() if split == "train"
               for word in re.findall("[a-z]+", text)}
    runs = list(product(ARMS, SEEDS, SAMPLE_SEEDS))
    with ThreadPoolExecutor(max_workers=5) as pool:
        batches = pool.map(lambda run: generate(args.compare_decoding, args.corpus, prompts, lexicon, run), runs)
        rows = [row for batch in batches for row in batch]
    write_table(args.reports / "text-pilot-gutenberg-long-generation.tsv",
                ("arm model_seed sample_seed prompt_set ebook prompt_offset characters repeated_4grams "
                 "total_4grams max_4gram_frequency complete_words known_words distinct_known_words continuation"
                 ).split(), rows)


if __name__ == "__main__":
    main()
