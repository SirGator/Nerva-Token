"""Select a repetition penalty on validation prose, then apply it to test prose."""

import argparse
import re
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

from prose_long_generation import corpus_for, generate, get_prompts
from prose_memory_readout import identity
from prose_update_budget import SAMPLE_SEEDS, SEEDS, check, write_table
from prose_word_context import read_cases, sample

PENALTIES = ("1", "1.2", "1.4")
ARMS = ("zero", "memory")
HEADER = ("split penalty arm model_seed sample_seed prompt_set ebook prompt_offset characters "
          "repeated_4grams total_4grams max_4gram_frequency complete_words known_words "
          "distinct_known_words continuation").split()


def validation_prompts(books):
    validation = [(book, text) for book, (split, text) in books.items() if split == "validation"]
    (book, text), = validation
    other = [text for split, text in books.values() if split != "validation"]
    result = {}
    for index in range(1, 11):
        offset = len(text) * index // 11
        prompt = text[offset:offset + 24]
        check(len(prompt) == 24 and not any(prompt in doc for doc in other)
              and prompt not in result, "invalid validation prompt")
        result[prompt] = ("validation", book, offset)
    return result


def generate_split(args, split, prompts, lexicon, penalties, arms):
    runs = list(product(penalties, arms, SEEDS, SAMPLE_SEEDS))

    def capture(task):
        penalty, *run = task
        rows = generate(args.compare_decoding, args.corpus, prompts, lexicon, run, repetition=penalty)
        return [(split, penalty, *row) for row in rows if row[6] == 256]

    with ThreadPoolExecutor(max_workers=5) as pool:
        return [row for batch in pool.map(capture, runs) for row in batch]


def first_words(args, penalties, arms=ARMS):
    cases = read_cases(args.corpus, args.reports)
    prompts = {prompt: (book, offset, word) for book, group in cases.items()
               for offset, (prompt, word, _) in group.items()}
    check(len(prompts) == 24, "unexpected next-word prompt count")

    def capture(task):
        penalty, *run = task
        model, _ = identity(args.corpus, run)
        rows = sample(args.compare_decoding, model, prompts, run, "--archived-space-boundary",
                      (f"--repetition-penalty={penalty}",))
        return [(penalty, *row) for row in rows]

    with ThreadPoolExecutor(max_workers=5) as pool:
        batches = pool.map(capture, product(penalties, arms, SEEDS, SAMPLE_SEEDS))
        return [row for batch in batches for row in batch]


def totals(rows):
    by_name = {name: HEADER.index(name) for name in
               ("repeated_4grams", "total_4grams", "max_4gram_frequency",
                "complete_words", "known_words", "distinct_known_words")}
    metrics = {name: sum(row[index] for row in rows) for name, index in by_name.items()}
    metrics["strong_repetitions"] = sum(row[by_name["max_4gram_frequency"]] >= 8 for row in rows)
    metrics["outputs"] = len(rows)
    check(metrics["complete_words"] > 0, "no complete words in sample")
    return metrics


def choose_penalty(validation):
    values = {penalty: totals([row for row in validation if row[1] == penalty]) for penalty in PENALTIES}
    original = values["1"]
    eligible = []
    for penalty, result in values.items():
        enough_words = 100 * result["complete_words"] >= 95 * original["complete_words"]
        baseline_share = original["known_words"] / original["complete_words"]
        share = result["known_words"] / result["complete_words"]
        accepted = enough_words and share >= baseline_share - 0.01
        print("validation", penalty, "eligible" if accepted else "excluded", result)
        if accepted:
            eligible.append(penalty)
    return min(eligible, key=lambda penalty: (
        values[penalty]["strong_repetitions"], values[penalty]["repeated_4grams"], float(penalty),
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("compare_decoding", type=Path)
    parser.add_argument("reports", type=Path)
    args = parser.parse_args()
    books = corpus_for(args.corpus, args.reports)
    lexicon = {word for split, text in books.values() if split == "train"
               for word in re.findall("[a-z]+", text)}
    validation = generate_split(args, "validation", validation_prompts(books), lexicon,
                                PENALTIES, ("memory",))
    selected = choose_penalty(validation)
    print("Selected penalty:", selected, flush=True)
    test_penalties = tuple(dict.fromkeys(("1", selected)))
    test = generate_split(args, "test", get_prompts(books), lexicon, test_penalties, ARMS)
    for penalty, arm in product(test_penalties, ARMS):
        print("test", penalty, arm, totals([row for row in test if row[1:3] == (penalty, arm)]))
    words = first_words(args, test_penalties)
    for penalty, arm in product(test_penalties, ARMS):
        hits = [row[-1] for row in words if row[:2] == (penalty, arm)]
        print("first words", penalty, arm, f"{sum(hits)}/{len(hits)}")
    write_table(args.reports / "text-pilot-gutenberg-repetition-control.tsv", HEADER, validation + test)
    write_table(args.reports / "text-pilot-gutenberg-repetition-first-word.tsv",
                "penalty arm model_seed sample_seed ebook target_offset exact_match".split(), words)


if __name__ == "__main__":
    main()
