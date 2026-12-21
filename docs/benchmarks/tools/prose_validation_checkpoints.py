"""Audit checkpoint selection on the full validation book and score frozen exports."""

import argparse
import hashlib
import re
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

from prose_context_length import evaluate_archive
from prose_long_generation import corpus_for
from prose_prompt_length import prompts_for, sample_archive
from prose_update_budget import SAMPLE_SEEDS, SEEDS, check, write_table
from prose_word_context import read_cases

START, END, INTERVAL = 8192, 10240, 256
POINT = re.compile(r"^full_validation_update=(\d+) loss=([\d.]+)$", re.M)
BEST = re.compile(r"^best_validation_update=(\d+) loss=([\d.]+)$", re.M)


def audit(args, seed):
    directory = args.corpus / f"bpe128-validation-{END}-{seed}"
    log = directory.with_suffix(".log").read_text()
    points = [(int(update), loss) for update, loss in POINT.findall(log)]
    check([update for update, _ in points] == list(range(START, END + 1, INTERVAL)),
          f"seed {seed}: incomplete validation trajectory")
    best_update, best_loss = min(points, key=lambda point: (float(point[1]), point[0]))
    check(BEST.findall(log) == [(str(best_update), best_loss)], f"seed {seed}: selection differs")

    # Each newly improving checkpoint must have a paired training and inference export.
    best = float("inf")
    improvements = set()
    for update, loss in points:
        if float(loss) < best:
            improvements.add(f"validation-{update}")
            best = float(loss)
    stored = {path.name for path in directory.glob("validation-*") if path.is_dir()}
    check(stored == improvements, f"seed {seed}: unexpected retained checkpoints")
    for candidate in stored:
        check(all((directory / candidate / name).is_file()
                  for name in ("model.nt", "training.nt")), f"{candidate}: incomplete export")

    rows = []
    for arm, update, path in (
        ("start", START, directory / f"validation-{START}"),
        ("selected", best_update, directory / f"validation-{best_update}"),
        ("terminal", END, directory),
    ):
        archive = path / "model.nt"
        expected = dict(points)[update]
        archive_hash = hashlib.sha256(archive.read_bytes()).hexdigest()
        for _, _, _, book, tokens, chars, loss, per_character in evaluate_archive(
            args.train_text, args.corpus, (arm, seed, 24), archive, ()
        ):
            if book == "pg514":
                check(loss == expected, f"seed {seed}/{arm}: validation loss changed after export")
            rows.append((arm, seed, update, book, tokens, chars, loss, per_character, archive_hash))
    return rows, [(seed, update, loss, int(update == best_update)) for update, loss in points]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("train_text", type=Path)
    parser.add_argument("reports", type=Path)
    parser.add_argument("--nerva-token", type=Path)
    args = parser.parse_args()
    books = corpus_for(args.corpus, args.reports)
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda seed: audit(args, seed), SEEDS))
    rows = [row for table, _ in results for row in table]
    trajectory = [row for _, table in results for row in table]
    counts = {}
    for _, _, _, book, tokens, chars, *_ in rows:
        check(counts.setdefault(book, (tokens, chars)) == (tokens, chars),
              f"{book}: evaluation targets changed")
    prefix = "text-pilot-gutenberg-validation-checkpoints"
    write_table(args.reports / f"{prefix}-loss.tsv",
                ("arm seed updates book predicted_tokens predicted_characters "
                 "nats_per_token nats_per_character archive_sha256").split(), rows)
    write_table(args.reports / f"{prefix}-trajectory.tsv",
                ("seed", "updates", "nats_per_token", "selected"), trajectory)
    if args.nerva_token is not None:
        prompts = prompts_for(books, read_cases(args.corpus, args.reports))
        lexicon = {word for split, text in books.values() if split == "train"
                   for word in re.findall("[a-z]+", text)}
        cases = {(arm, seed): update for arm, seed, update, *_ in rows
                 if arm in ("selected", "terminal")}

        def generate(case):
            ((arm, seed), update), sample_seed = case
            directory = args.corpus / f"bpe128-validation-{END}-{seed}"
            if arm == "selected":
                directory /= f"validation-{update}"
            return sample_archive(args.nerva_token, directory / "model.nt", (), prompts,
                                  lexicon, (arm, seed, sample_seed))

        with ThreadPoolExecutor(max_workers=5) as pool:
            generated = [row for batch in pool.map(
                generate, product(cases.items(), SAMPLE_SEEDS)
            ) for row in batch]
        write_table(args.reports / f"{prefix}-generation.tsv",
                    ("arm seed sample_seed ebook target_offset prompt_characters target_word "
                     "first_word exact_match repeated_4grams total_4grams max_4gram_count "
                     "complete_words known_words unique_known_words continuation_prefix").split(),
                    generated)
    for arm in ("start", "selected", "terminal"):
        for split in ("validation", "test"):
            value = mean(float(row[7]) for row in rows
                         if row[0] == arm and books[row[3][2:]][0] == split)
            print(arm, split, f"{value:.6f}")


if __name__ == "__main__":
    main()
