"""Audit paired continuations on the fixed held-out Gutenberg prompts."""

import argparse
import json
import re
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("reports", type=Path)
    parser.add_argument("log", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    books = corpus_for(args.corpus, args.reports, "text-pilot-gutenberg-expanded-corpus.tsv")
    cases = read_cases(args.corpus, args.reports)
    prompts = {key: pair for key, pair in prompts_for(books, cases).items() if key[2] == 48}
    lexicon = {word for split, text in books.values() if split == "train"
               for word in re.findall("[a-z]+", text)}
    rows = paired_rows(args.log.read_text(), prompts, lexicon)
    write_table(args.output, FIELDS, rows)
    for model in ("nerva", "transformer"):
        group = [row for row in rows if row[0] == model]
        print(model, "first words", sum(row[6] for row in group), len(group),
              "repeated 4-grams", sum(row[7] for row in group), sum(row[8] for row in group))


if __name__ == "__main__":
    main()
