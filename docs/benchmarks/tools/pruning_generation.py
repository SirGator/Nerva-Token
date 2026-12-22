"""Generate paired continuations from full and pruned archives on fixed held-out prompts."""

import argparse
import ast
import csv
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import re
import subprocess

from prose_long_generation import corpus_for, get_prompts, metrics

CHARACTERS = 128
SAMPLE_SEEDS = (149, 243)


def generate(decoder, archive, prompts, sample_seed):
    command = [decoder, archive, "--base-backbone", f"--sample-seed={sample_seed}",
               f"--characters={CHARACTERS}", *prompts]
    raw = subprocess.check_output(command, text=True)
    results = {}
    for row in csv.DictReader(raw.splitlines(), delimiter="\t", quoting=csv.QUOTE_NONE):
        prompt = ast.literal_eval(row["prompt"])
        text = ast.literal_eval(row["continuation"])
        if (row["policy"] != "base-backbone" or prompt not in prompts
                or prompt in results or len(text) != CHARACTERS):
            raise ValueError(f"{archive}: missing or invalid continuation")
        results[prompt] = text
    if results.keys() != prompts.keys():
        raise ValueError(f"{archive}: incomplete prompt coverage")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("decoder", "corpus", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("models", nargs="+", metavar="LABEL=FULL,PRUNED")
    args = parser.parse_args()
    pairs = {}
    for value in args.models:
        label, equals, paths = value.partition("=")
        full, comma, pruned = paths.partition(",")
        if not label.isalnum() or label in pairs or not equals or not comma or not full or not pruned:
            parser.error(f"invalid model pair {value!r}")
        pairs[label] = Path(full), Path(pruned)
    reports = Path(__file__).resolve().parents[1]
    books = corpus_for(args.corpus, reports, "text-pilot-gutenberg-expanded-corpus.tsv")
    prompts = get_prompts(books)
    lexicon = {word for split, text in books.values() if split == "train" for word in re.findall("[a-z]+", text)}
    args.output.mkdir()
    with ThreadPoolExecutor(max_workers=2) as pool, (args.output / "continuations.tsv").open("w") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(("model_seed", "sample_seed", "arm", "ebook", "offset", "prompt", "continuation",
                         "repeat_4grams", "total_4grams", "max_4gram_count", "complete_words",
                         "known_words", "distinct_known_words"))
        for label, sample_seed in product(pairs, SAMPLE_SEEDS):
            jobs = [pool.submit(generate, args.decoder.resolve(), archive, prompts, sample_seed)
                    for archive in pairs[label]]
            for arm, job in zip(("full", "pruned"), jobs, strict=True):
                for prompt, text in job.result().items():
                    _, book, offset = prompts[prompt]
                    writer.writerow((label, sample_seed, arm, book, offset, prompt, text, *metrics(text, lexicon)))
            stream.flush()


if __name__ == "__main__":
    main()
