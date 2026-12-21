"""Compare sampled continuations for short and long versions of held-out prompts."""

import argparse
import ast
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

from prose_long_generation import corpus_for, metrics
from prose_memory_readout import identity
from prose_readout_prefix import ARMS as FIT_ARMS
from prose_update_budget import SAMPLE_SEEDS, SEEDS, WORD, check, write_table
from prose_word_context import read_cases

ARMS = ("attention-zero", "attention", "associative", "memory")
LENGTHS = (48, 192)
HORIZON = 64


def prompts_for(books, cases):
    prompts = {}
    development = [text for split, text in books.values() if split != "test"]
    for book, offsets in cases.items():
        _, text = books[book]
        for offset, (suffix, target, _) in offsets.items():
            for length in LENGTHS:
                prompt = text[max(0, offset - length):offset]
                check(len(prompt) == length and prompt.endswith(suffix)
                      and not any(prompt in doc for doc in development),
                      f"{book}/{offset}/{length}: invalid held-out prompt")
                prompts[book, offset, length] = (prompt, target)
    return prompts


def sample(binary, corpus, prompts, lexicon, run, fits=None):
    arm, seed, _ = run
    if fits is None:
        model, options = identity(corpus, run)
    else:
        model, options = fits / f"{arm}-{seed}.nt", ("--archived-readout",)
    return sample_archive(binary, model, options, prompts, lexicon, run)


def sample_archive(binary, model, options, prompts, lexicon, run):
    _, _, sample_seed = run
    raw = subprocess.check_output(
        [binary, "generate-stream", model, "96", *options,
         f"--sample-seed={sample_seed}", "--temperature=0.8"],
        input="".join(f"{prompt}\n" for prompt, _ in prompts.values()), text=True,
    )
    rows = []
    for (key, (prompt, target)), record in zip(prompts.items(), raw.splitlines(), strict=True):
        text = ast.literal_eval(record)
        check(text.startswith(prompt), f"{key}: prompt differs in stream output")
        continuation = text[len(prompt):]
        check(len(continuation) >= HORIZON, f"{key}: continuation shorter than probe")
        first = WORD.match(continuation)
        prefix = continuation[:HORIZON]
        rows.append((*run, *key, target, first[0] if first else "",
                     int(first is not None and first[0] == target),
                     *metrics(prefix, lexicon), repr(prefix)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("nerva_token", type=Path)
    parser.add_argument("reports", type=Path)
    parser.add_argument("--fits", type=Path, help="directory with warm/cold readout fit archives")
    args = parser.parse_args()
    if args.fits is None:
        arms = ARMS
        report = "text-pilot-gutenberg-prompt-length.tsv"
    else:
        arms = FIT_ARMS
        report = "text-pilot-gutenberg-readout-prefix-generation.tsv"
    books = corpus_for(args.corpus, args.reports)
    cases = read_cases(args.corpus, args.reports)
    prompts = prompts_for(books, cases)
    lexicon = {word for split, text in books.values() if split == "train"
               for word in re.findall("[a-z]+", text)}
    runs = list(product(arms, SEEDS, SAMPLE_SEEDS))
    with ThreadPoolExecutor(max_workers=5) as pool:
        rows = [row for batch in pool.map(
            lambda run: sample(args.nerva_token, args.corpus, prompts, lexicon, run, args.fits), runs
        ) for row in batch]
    write_table(args.reports / report,
                ("arm seed sample_seed ebook target_offset prompt_characters target_word "
                 "first_word exact_match repeated_4grams total_4grams max_4gram_count "
                 "complete_words known_words unique_known_words continuation_prefix").split(), rows)
    for arm, length in product(arms, LENGTHS):
        group = [row for row in rows if row[0] == arm and row[5] == length]
        hits = sum(row[8] for row in group)
        repeated = sum(row[9] for row in group)
        total = sum(row[10] for row in group)
        print(arm, length, f"exact={hits}/{len(group)}", f"repeats={repeated}/{total}")
    for arm in arms:
        short, long = ([row for row in rows if row[0] == arm and row[5] == length]
                       for length in LENGTHS)
        identical = 0
        for left, right in zip(short, long, strict=True):
            check(left[:5] == right[:5], "unpaired prompt results")
            identical += left[-1] == right[-1]
        print(arm, f"identical_prefixes={identical}/{len(short)}")


if __name__ == "__main__":
    main()
