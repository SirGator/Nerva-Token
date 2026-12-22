"""Audit paired continuations on the fixed held-out Gutenberg prompts."""

import argparse
import ast
import json
import math
import re
from collections import Counter
from pathlib import Path

from prose_long_generation import corpus_for, metrics
from prose_prompt_length import HORIZON, prompts_for
from prose_update_budget import WORD, check, write_table
from prose_word_context import read_cases

QUOTED = r'"(?:[^"\\]|\\.)*"'
RECORD = re.compile(
    rf"comparison_prompt=(\d+) prompt=({QUOTED}) nerva=({QUOTED}) transformer=({QUOTED})"
)
FIELDS = (
    "model ebook target_offset prompt target_word first_word exact_match repeated_4grams "
    "total_4grams max_4gram_count complete_words known_words unique_known_words continuation"
).split()

SAMPLING = re.compile(
    r"^comparison_sample_seed=(\d+) temperature=(\S+) top_p=(\S+)"
    r"(?: repetition_penalty=(\S+) repetition_window=(\d+))?$",
    re.MULTILINE,
)
SAMPLE_SETTINGS = ("sample_seed", "temperature", "top_p", "repetition_penalty", "repetition_window")
SAMPLED_FIELDS = (*SAMPLE_SETTINGS, *FIELDS)


def paired_rows(log, prompts, lexicon):
    records = (line for line in log.splitlines() if line.startswith("comparison_prompt="))
    rows = []
    for index, (case, line) in enumerate(zip(prompts.items(), records, strict=True), 1):
        (book, offset, _), (expected, target) = case
        record = RECORD.fullmatch(line)
        check(record is not None, f"invalid comparison output at prompt {index}")
        number, raw_prompt, *continuations = record.groups()
        prompt = json.loads(raw_prompt)
        check(int(number) == index and prompt == expected, f"prompt {index} differs from held-out case")
        for model, raw_text in zip(("nerva", "transformer"), continuations, strict=True):
            text = json.loads(raw_text)
            check(len(text) >= HORIZON, f"short continuation for {model} at prompt {index}")
            first = WORD.match(text)
            word = first[0] if first else ""
            rows.append((model, book, offset, repr(prompt), target, word, int(word == target),
                         *metrics(text[:HORIZON], lexicon), repr(text)))
    check(bool(rows), "no paired continuations")
    return rows


def sampled_rows(logs, prompts, lexicon):
    combined = []
    seeds = set()
    settings = None
    for log in logs:
        metadata = SAMPLING.findall(log)
        check(len(metadata) == 1, "sample log needs exactly one seed and settings line")
        raw_seed, temperature, top_p, penalty, window = metadata[0]
        penalty, window = penalty or "1", window or "0"
        seed = int(raw_seed)
        check(seed not in seeds, f"duplicate comparison sample seed {seed}")
        seeds.add(seed)
        current = float(temperature), float(top_p), float(penalty), int(window)
        check(all(map(math.isfinite, current[:3])) and
              current[0] > 0 and 0 < current[1] <= 1 and current[2] >= 1,
              "invalid comparison sampling settings")
        if settings is None:
            settings = current
        check(current == settings, "comparison sample settings differ across seeds")
        combined.extend((seed, temperature, top_p, penalty, window, *row)
                        for row in paired_rows(log, prompts, lexicon))
    return combined


def print_totals(rows):
    for model in ("nerva", "transformer"):
        group = [row for row in rows if row[0] == model]
        print(model, "first words", sum(row[6] for row in group), len(group),
              "repeated 4-grams", sum(row[7] for row in group), sum(row[8] for row in group))


def phrase_support(continuations):
    """Count five-word sequences once per continuation, ignoring punctuation and case."""
    counts = Counter()
    for text in continuations:
        words = WORD.findall(text.lower())
        counts.update(set(zip(words, words[1:], words[2:], words[3:], words[4:])))
    return sorted(counts.items(), key=lambda entry: (-entry[1], entry[0]))


def print_phrase_support(rows, sample_seed=None):
    for model in ("nerva", "transformer"):
        texts = [ast.literal_eval(row[-1]) for row in rows if row[0] == model]
        phrases = phrase_support(texts)
        if phrases:
            phrase, count = phrases[0]
            label = "greedy" if sample_seed is None else f"sample seed {sample_seed}"
            print(model, label, "most shared five-word phrase", repr(" ".join(phrase)),
                  count, len(texts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("reports", type=Path)
    parser.add_argument("log", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sample-log", type=Path, action="append", default=[],
                        help="include another sampling log with the same settings")
    args = parser.parse_args()
    books = corpus_for(args.corpus, args.reports, "text-pilot-gutenberg-expanded-corpus.tsv")
    cases = read_cases(args.corpus, args.reports)
    prompts = {key: pair for key, pair in prompts_for(books, cases).items() if key[2] == 48}
    lexicon = {word for split, text in books.values() if split == "train"
               for word in re.findall("[a-z]+", text)}
    primary = args.log.read_text()
    if args.sample_log or SAMPLING.search(primary):
        rows = sampled_rows([primary, *(path.read_text() for path in args.sample_log)], prompts, lexicon)
        write_table(args.output, SAMPLED_FIELDS, rows)
        prefix = len(SAMPLE_SETTINGS)
        print_totals([row[prefix:] for row in rows])
        for seed in sorted({row[0] for row in rows}):
            print_phrase_support([row[prefix:] for row in rows if row[0] == seed], seed)
    else:
        rows = paired_rows(primary, prompts, lexicon)
        write_table(args.output, FIELDS, rows)
        print_totals(rows)
        print_phrase_support(rows)


if __name__ == "__main__":
    main()
