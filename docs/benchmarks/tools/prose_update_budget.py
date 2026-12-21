"""Compare adjacent update budgets on the pinned Gutenberg prose pilot."""

import argparse
import ast
import csv
import hashlib
import re
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SEEDS = (17, 37, 91)
SAMPLE_SEEDS = (73, 149, 223)
BOOKS = ("pg55", "pg16")
WORD = re.compile("[a-z]+(?:'[a-z]+)?")
MODELS = ("nerva", "transformer", "bigram")
VALIDATION = re.compile(
    r"^validation_update=(\d+) nerva=([\d.]+) transformer=([\d.]+)$", re.M
)
DOCUMENT = re.compile(
    r'^full_document="([^"]+)" predictions=(\d+) nerva=([\d.]+) '
    r'transformer=([\d.]+) bigram=([\d.]+)$', re.M
)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def metric(log, name):
    match = re.search(rf"^{name}=([\d.]+)$", log, re.M)
    check(match is not None, f"missing training metric {name}")
    return match[1]


def write_table(path, fields, rows):
    with path.open("w") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n",
                            quoting=csv.QUOTE_NONE, quotechar=None)
        writer.writerow(fields)
        writer.writerows(rows)


def losses(corpus, prior, texts, budgets):
    rows = []
    validation = []
    timeline = []
    for seed in SEEDS:
        previous = None
        for updates in budgets:
            stem = f"bpe128-matched-{updates}-{seed}"
            log = (corpus / f"{stem}.log").read_text()
            check("synapses_embedding_head=145969 " in log and
                  f"seed={seed} transformer_parameters=146095 " in log and
                  "vocab=175 train_tokens=457397 validation_tokens=8866 test_tokens=8467 " in log,
                  f"{stem}: unexpected model or token counts")
            valid = metric(log, "validation_after")
            validation.append((updates, seed, valid, metric(log, "transformer_validation_after"),
                               metric(log, "train_seconds"), metric(log, "transformer_train_seconds")))
            lower = int(metric(log, "resumed_after_update"))
            if previous is not None:
                check(lower == budgets[0] and metric(log, "validation_before") == previous,
                      f"{stem}: checkpoint mismatch")
            points = VALIDATION.findall(log)
            check(0 < lower < updates and lower % 256 == 0, f"{stem}: invalid starting update")
            check([int(point[0]) for point in points] == list(range(lower + 256, updates + 1, 256))
                  and points[-1][1:] == (valid, metric(log, "transformer_validation_after")),
                  f"{stem}: incomplete validation trajectory")
            timeline.extend((seed, *point) for point in points)
            previous = valid
            documents = DOCUMENT.findall(log)
            check(tuple(Path(row[0]).stem for row in documents) == BOOKS,
                  f"{stem}: wrong test documents")
            for (path, count, *scores), book in zip(documents, BOOKS, strict=True):
                baseline = prior[seed, book]
                chars = len(texts[book].strip()) - 1
                check(count == baseline["predicted_tokens"] and
                      str(chars) == baseline["predicted_characters"] and
                      scores[-1] == baseline["bigram_nats_per_token"],
                      f"{path}: test or bigram changed")
                rows.append([updates, seed, book, count, chars, *scores,
                             *(f"{int(count) * float(score) / chars:.9f}" for score in scores)])
    return rows, validation, timeline


def generate(decoder, corpus, prompts, next_words, lexicon, seed_pair):
    updates, model_seed, sample_seed = seed_pair
    archive = corpus / f"bpe128-matched-{updates}-{model_seed}" / "model.nt"
    raw = subprocess.check_output(
        [decoder, archive, "--memory-mix=0", f"--sample-seed={sample_seed}", *prompts, *next_words],
        text=True,
    )
    by_policy = {}
    for line in raw.splitlines()[1:]:
        prompt, policy, repeated, windows, continuation = line.split("\t")
        key = ast.literal_eval(prompt), policy
        check(key not in by_policy, "duplicate decoder row")
        by_policy[key] = (prompt, int(repeated), int(windows), continuation)
    check(len(by_policy) == 2 * (len(prompts) + len(next_words)), "unexpected decoder rows")
    rows = []
    matches = []
    for prompt in [*prompts, *next_words]:
        first = by_policy[prompt, "backbone"]
        check(first == by_policy[prompt, "multiscale"], "zero-mix control differs")
        encoded, repeated, windows, continuation = first
        text = ast.literal_eval(continuation)
        grams = [text[i:i + 4] for i in range(len(text) - 3)]
        check(len(text) == 64 and windows == len(grams) == 61 and
              repeated == windows - len(set(grams)), "inconsistent continuation metrics")
        if prompt in next_words:
            book, offset, reference = next_words[prompt]
            word = WORD.match(text.lstrip(" "))
            matches.append((updates, model_seed, sample_seed, book, offset,
                            int(word is not None and word[0] == reference)))
            continue
        book = prompts[prompt]
        complete = re.split("[^a-z]+", text)[1:-1]
        known = [word for word in complete if word in lexicon]
        rows.append((updates, model_seed, sample_seed, book, encoded, repeated, windows,
                     len(known), len(complete), len(set(known)), continuation))
    return rows, matches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("decoder", type=Path)
    parser.add_argument("reports", type=Path)
    parser.add_argument("--budgets", nargs=2, type=int, default=(4096, 8192),
                        metavar=("BASE", "EXTENDED"))
    args = parser.parse_args()
    budgets = args.budgets
    if not 0 < budgets[0] < budgets[1] or any(value % 256 for value in budgets):
        parser.error("budgets must be increasing positive multiples of 256")
    reports = args.reports
    prior_path = reports / "text-pilot-gutenberg-matched-resume-loss.tsv"
    with prior_path.open() as stream:
        prior = {(int(row["model_seed"]), row["book"]): row
                 for row in csv.DictReader(stream, delimiter="\t") if row["updates"] == "4096"}
    corpus_text = {}
    with (reports / "text-pilot-gutenberg-corpus.tsv").open() as stream:
        for record in csv.DictReader(stream, delimiter="\t"):
            book = f'pg{record["ebook"]}'
            raw = (args.corpus / f"{book}.txt").read_bytes()
            check(hashlib.sha256(raw).hexdigest() == record["text_sha256"], f"{book}: wrong corpus")
            corpus_text[book] = raw.decode("utf-8")
    texts = {book: corpus_text[book] for book in BOOKS}
    loss_rows, validation_rows, timeline = losses(args.corpus, prior, texts, budgets)
    training = [corpus_text[book] for book in ("pg11", "pg12", "pg76")]
    validation = corpus_text["pg514"]
    lexicon = {word for text in training for word in re.findall("[a-z]+", text)}
    prompts = {}
    for book, text in texts.items():
        for index in range(1, 6):
            offset = len(text) * index // 6
            prompt = text[offset:offset + 24]
            check(prompt not in prompts and
                  all(prompt not in document for document in [*training, validation]),
                  "prompt overlaps or repeats")
            prompts[prompt] = book[2:]
    next_words = {}
    for book, text in texts.items():
        for index in range(1, 13):
            offset = len(text) * index // 13
            start = offset + re.search(r" (?=[a-z])", text[offset:]).end()
            prompt = text[start - 48:start]
            check(len(prompt) == 48 and prompt not in next_words and
                  all(prompt not in document for document in [*training, validation]),
                  "next-word prompt overlaps or repeats")
            next_words[prompt] = (book[2:], start, WORD.match(text, start)[0])
    tasks = [(updates, seed, sample) for updates in budgets
             for seed in SEEDS for sample in SAMPLE_SEEDS]
    with ThreadPoolExecutor(max_workers=5) as pool:
        batches = list(pool.map(
            lambda task: generate(args.decoder, args.corpus, prompts, next_words, lexicon, task),
            tasks,
        ))
    generation = [row for rows, _ in batches for row in rows]
    matches = [row for _, rows in batches for row in rows]
    prefix = f"text-pilot-gutenberg-{budgets[-1]}"
    artifacts = []
    for updates in budgets:
        for seed in SEEDS:
            stem = f"bpe128-matched-{updates}-{seed}"
            for relative in (f"{stem}.log", f"{stem}/model.nt", f"{stem}/training.nt"):
                data = (args.corpus / relative).read_bytes()
                artifacts.append((updates, seed, relative, len(data), hashlib.sha256(data).hexdigest()))
    write_table(reports / f"{prefix}-artifacts.tsv",
                "updates model_seed path bytes sha256".split(), artifacts)
    write_table(reports / f"{prefix}-loss.tsv",
                ["updates", "model_seed", "book", "predicted_tokens", "predicted_characters",
                 *(f"{model}_nats_per_{unit}" for unit in ("token", "character") for model in MODELS)],
                loss_rows)
    write_table(reports / f"{prefix}-validation.tsv",
                "updates model_seed nerva transformer nerva_segment_seconds transformer_total_seconds".split(),
                validation_rows)
    write_table(reports / f"{prefix}-trajectory.tsv",
                "model_seed updates nerva transformer".split(), timeline)
    write_table(reports / f"{prefix}-generation.tsv",
                ("updates model_seed sample_seed ebook prompt repeated_4grams total_4grams "
                 "known_words complete_words distinct_known_words continuation").split(), generation)
    write_table(reports / f"{prefix}-next-word.tsv",
                "updates model_seed sample_seed ebook target_offset exact_match".split(), matches)
    for updates in budgets:
        metrics = Counter()
        for row in generation:
            if row[0] == updates:
                metrics.update(repeated_4grams=row[5], total_4grams=row[6],
                               distinct_known_words=row[9], complete_words=row[8])
        hits = [row[-1] for row in matches if row[0] == updates]
        print(updates, dict(metrics), f"exact next words {sum(hits)}/{len(hits)}")


if __name__ == "__main__":
    main()
