"""Probe free continuations using mixture weights already selected on validation."""

import argparse
import ast
import csv
import math
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

from prose_long_generation import corpus_for, metrics
from prose_update_budget import SAMPLE_SEEDS, SEEDS, WORD, check, write_table
from prose_update_mixture import BUDGETS, TRAINING
from prose_word_context import read_cases

HORIZON = 64


def selected_weights(report):
    with report.open() as stream:
        chosen = [(int(row["updates"]), int(row["seed"]), float(row["nerva_weight"]))
                  for row in csv.DictReader(stream, delimiter="\t")
                  if row["split"] == "validation" and row["validation_selected"] == "1"]
    result = {(budget, seed): weight for budget, seed, weight in chosen}
    check(len(chosen) == len(result) and set(result) == set(product(BUDGETS, SEEDS)),
          "expected one preselected validation weight per archive")
    check(all(0 < weight < 1 for weight in result.values()), "expected an interior mixture arm")
    return result


def generate(args, cases, lexicon, weights, run):
    budget, seed, sample_seed = run
    weight = weights[budget, seed]
    archive = args.corpus / f"bpe128-matched-{budget}-{seed}" / "model.nt"
    raw = subprocess.check_output(
        [args.train_text, "--generate-mix", archive, str(weight),
         "--space-boundary", f"--sample-seed={sample_seed}",
         f"--repetition-penalty={args.penalty}",
         *(args.corpus / f"{book}.txt" for book in TRAINING), "--", *cases],
        text=True,
    )
    arms = {0.: "bigram", weight: "mixed", 1.: "nerva"}
    seen = set()
    rows = []
    for row in csv.DictReader(raw.splitlines(), delimiter="\t", quoting=csv.QUOTE_NONE):
        if row["policy"] != "sample":
            continue
        prompt = ast.literal_eval(row["prompt"])
        book, offset, target = cases[prompt]
        fraction = float(row["nerva_weight"])
        arm = arms[fraction]
        check((prompt, arm) not in seen, "duplicate generation row")
        seen.add((prompt, arm))
        continuation = ast.literal_eval(row["continuation"])
        check(len(continuation) >= HORIZON, "continuation shorter than probe")
        first = WORD.match(continuation)
        prefix = continuation[:HORIZON]
        rows.append((*run, book, offset, arm, fraction, target, first[0] if first else "",
                     int(first is not None and first[0] == target),
                     *metrics(prefix, lexicon), repr(prefix)))
    check(len(seen) == len(cases) * len(arms), "incomplete continuation set")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("train_text", type=Path)
    parser.add_argument("reports", type=Path)
    parser.add_argument("--penalty", type=float, default=1.0)
    args = parser.parse_args()
    if not math.isfinite(args.penalty) or args.penalty < 1:
        parser.error("penalty must be finite and at least one")
    books = corpus_for(args.corpus, args.reports)
    cases = {prompt: (book, offset, word)
             for book, group in read_cases(args.corpus, args.reports).items()
             for offset, (prompt, word, _) in group.items()}
    check(len(cases) == 24 and not any(
        prompt in text for prompt in cases for split, text in books.values()
        if split != "test"
    ), "held-out prompts overlap or repeat")
    lexicon = {word for split, text in books.values() if split == "train"
               for word in re.findall("[a-z]+", text)}
    weights = selected_weights(args.reports / "text-pilot-gutenberg-10240-mixture.tsv")
    runs = list(product(BUDGETS, SEEDS, SAMPLE_SEEDS))
    with ThreadPoolExecutor(max_workers=5) as pool:
        rows = [row for batch in pool.map(
            lambda run: generate(args, cases, lexicon, weights, run), runs
        ) for row in batch]
    # The bigram has no learned neural dependence at its mixture endpoint.
    control = {}
    for budget, seed, sample, book, offset, arm, _, _, _, *output in rows:
        if arm == "bigram":
            key = sample, book, offset
            check(control.setdefault(key, output) == output,
                  f"{budget}/{seed}: bigram output differs across archives")
    suffix = "generation" if args.penalty == 1 else f"generation-penalty-{args.penalty:g}"
    write_table(args.reports / f"text-pilot-gutenberg-10240-mixture-{suffix}.tsv",
                ("updates seed sample_seed ebook target_offset arm nerva_weight target_word "
                 "first_word exact_match repeated_4grams total_4grams max_4gram_count "
                 "complete_words known_words unique_known_words continuation_prefix").split(), rows)
    for budget, arm in product(BUDGETS, ("bigram", "mixed", "nerva")):
        group = [row for row in rows if row[0] == budget and row[5] == arm]
        print(budget, arm, f"exact={sum(row[9] for row in group)}/{len(group)}",
              f"repeats={sum(row[10] for row in group)}/{sum(row[11] for row in group)}",
              f"known={sum(row[14] for row in group)}/{sum(row[13] for row in group)}")


if __name__ == "__main__":
    main()
