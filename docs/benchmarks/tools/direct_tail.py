"""Branch the fine-tuning phase at a shared optimizer and network checkpoint."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import hashlib
import math
from collections import Counter
import numpy as np
import shutil
import subprocess

from direct_assignment import SEEDS, TRAINING, REPLAY, subdir
from direct_binding import check_sentences
from direct_cell_recording import compare, load
from direct_frozen_binding import FIELDS, WORDS, grouped
from direct_margin import separate
from direct_selectivity import decomposition, winners
from direct_data import read
from direct_stories import measure, write

ARMS = ("random", "paired", "balanced", "crossed", "reversed")
STEPS = (0, 3024, 6048, 9072, 12096)
METRICS = ("phase", "updates", "train_targets", "rows", "nll", "verb_nll", "teacher1", "teacher2")


def build(folder):
    subprocess.run(["cargo", "build", "--release", "--locked", "--example", "neural_signal",
                    "--features", "checkpoint"], check=True)
    folder.mkdir()
    return Path(shutil.copy("target/release/examples/neural_signal", folder))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def historical(seed):
    return [r for r in read(TRAINING / subdir(seed) / "results.tsv") if r["arm"] == "gate27"]


def check_fit(r, previous):
    if any(r[k] != previous[k] for k in METRICS):
        raise ValueError(f"reproduction failed {r}")


def prefix(directory, jobs):
    binary = build(directory)
    def train(seed):
        path = directory / f"{seed}-prefix.tsv"
        detail, archive = path.with_suffix(".free"), path.with_suffix(".nvt")
        args = ["--binding-load", "--save-prefix", "--order", "gate27", "interval",
                str(seed), "12", "short", detail, archive]
        seconds, peak = measure(binary, args, path)
        records = read(path)
        key = digest(archive)
        if read(detail) or len(records) != 4:
            raise ValueError("unexpected rows before fine-tuning")
        for r, old in zip(records, historical(seed)[:4], strict=True):
            check_fit(r, old)
        print(seed, key, seconds, flush=True)
        return [dict(**r, sha256=key, elapsed_seconds=f"{seconds:.6f}", peak_rss_kib=peak)
                for r in records]

    with ThreadPoolExecutor(jobs) as pool:
        write(directory / "prefix.tsv", [r for group in pool.map(train, SEEDS) for r in group])


def prefix_ids(folder):
    grouped_runs = grouped(folder / "prefix.tsv", ("seed",))
    ids = {}
    for seed in SEEDS:
        run = grouped_runs.pop((str(seed),))
        for r, old in zip(run, historical(seed)[:4], strict=True):
            check_fit(r, old)
        if len({r["sha256"] for r in run}) != 1 or len(run[0]["sha256"]) != 64:
            raise ValueError("unrecognized starting point")
        ids[seed] = run[0]["sha256"]
    if grouped_runs or len(set(ids.values())) != len(SEEDS):
        raise ValueError("expected exactly three different developed graphs")
    return ids


def diagnose(binary, path, details, meta):
    raw = path.with_suffix(".bin")
    preds = path.with_suffix(".predictions")
    seconds, peak = measure(binary, ["--binding-load", "--selectivity-validation", path, raw], preds)
    stages = ("validation", "no-write")
    y, predicted = compare(path, [r for r in details if r["stage"] in stages], read(preds), stages)
    graph, x, signals = load(raw)
    for k, stage in enumerate(stages):
        z, _ = decomposition(graph, x[k].astype(float)[:, :, -2], signals[k].astype(float))
        error = np.max(np.abs(np.tanh(z) - x[k, :, :, -1, :][..., graph["ports"]]))
        if error > 2e-5 or not np.array_equal(winners(z), predicted[k]):
            raise ValueError("inexact last step")
        for i, labels in enumerate(y[k]):
            a, b = labels[:2]
            v = z[i, :, a] - z[i, :, b]
            case = separate(v, np.array_equal(labels, predicted[k, i]))[0]
            yield dict(**meta, stage=stage, square=i, case=case, **dict(zip("abcd", v)),
                       max_error=error, analysis_seconds=f"{seconds:.6f}", analysis_rss_kib=peak)


def train_tails(directory, source, jobs):
    ids = prefix_ids(source)
    binary = build(directory)
    shutil.copy(source / "prefix.tsv", directory)

    def evaluate(key):
        seed, arm = key
        checkpoint = source / f"{seed}-prefix.nvt"
        if digest(checkpoint) != ids[seed]:
            raise ValueError("wrong prefix graph")
        path = directory / f"{seed}-{arm}.tsv"
        detail, archive = path.with_suffix(".free"), path.with_suffix(".nvt")
        args = ["--binding-load", "--tail", arm, str(seed), checkpoint, detail, archive]
        seconds, peak = measure(binary, args, path)
        meta = dict(prefix=ids[seed], sha256=digest(archive), elapsed_seconds=f"{seconds:.6f}",
                    peak_rss_kib=peak)
        rows = [dict(**r, **meta) for r in read(path)]
        key = dict(seed=seed, arm=arm)
        outputs = [dict(**key, **r) for r in read(detail)]
        observations = list(diagnose(binary, archive, outputs, key))
        write(path.with_suffix(".meta"), rows)
        write(path.with_suffix(".margins"), observations)
        print(seed, arm, rows[1]["both_queries"], rows[1]["verb_nll"], seconds, flush=True)
        return rows, outputs, observations

    with ThreadPoolExecutor(jobs) as pool:
        runs = list(pool.map(evaluate, product(SEEDS, ARMS)))
    for i, name in enumerate(("results", "free", "margins")):
        write(directory / (name + ".tsv"), [r for run in runs for r in run[i]])
    report(directory)


def selection(scores):
    def rank(arm):
        values = scores[arm]
        return (-sum(v[0] for v in values), -sum(v[1] for v in values),
                sum(v[2] for v in values), ARMS.index(arm))
    best = min(ARMS[1:], key=rank)
    gains = [a[0]-b[0] for a, b in zip(scores[best], scores["random"], strict=True)]
    return best, min(gains) >= 0 and sum(gains) >= 3*len(SEEDS)


def report(directory):
    ids = prefix_ids(directory)
    runs = grouped(directory/"results.tsv", ("seed", "arm"))
    outputs = grouped(directory/"free.tsv", ("seed", "arm", "stage"))
    analysis = grouped(directory/"margins.tsv", ("seed", "arm", "stage"))
    prompts, scores = {}, {arm: [] for arm in ARMS}
    counts = {arm: Counter() for arm in ARMS}
    elapsed, analysis_seconds, peak = 0., 0., 0
    for seed, arm in product(SEEDS, ARMS):
        key = (str(seed), arm)
        run = runs.pop(key)
        if ([r["stage"] for r in run] != ["fit", "validation", "no-write"]
                or len({r["sha256"] for r in run}) != 1 or len(run[0]["sha256"]) != 64):
            raise ValueError("incomplete measurements")
        if arm == "random":
            check_fit(run[0], historical(seed)[4])
            origin = REPLAY / subdir(seed)
            old = grouped(origin/"results.tsv", ("arm", "stage"))
            previous = grouped(origin/"free.tsv", ("arm", "stage"))
        elapsed += float(run[0]["elapsed_seconds"])
        peak = max(peak, int(run[0]["peak_rss_kib"]))
        for r in run:
            stage = r["stage"]
            check = (*key, stage)
            rows = outputs.pop(check)
            n = 336 if stage == "fit" else 96
            if ((r["prefix"], r["phase"], r["updates"], r["train_targets"], r["vocab"]) !=
                    (ids[seed], "FineTuning", "12096", "3628800", "109")
                    or len(rows) != n or int(r["teacher1"]) != int(r["free1"])
                    or not 0 <= int(r["teacher2"]) <= n
                    or any(not 0 <= float(r[k]) < math.inf for k in ("verb_nll", "nll"))):
                raise ValueError("incorrect training conditions")
            # Here the no-write control concerns the validation set, unlike the load study.
            check_sentences(rows, dict(r, stage="validation" if stage == "no-write" else stage),
                            prompts, query=2, length=16)
            if stage == "fit":
                continue
            if arm == "random":
                baseline, = old["gate27", stage]
                if (any(r[k] != baseline[k] for k in (*FIELDS, "sha256"))
                        or any(a[k] != b[k] for a, b in zip(rows, previous["gate27", stage], strict=True)
                               for k in WORDS)):
                    raise ValueError("the reference did not replay the archived graph and answers")
            if stage == "validation":
                perfect = sum(all(a["target"] == a["continuation"] for a in rows[i:i+8])
                              for i in range(0, 96, 8))
                scores[arm].append((int(r["both_queries"]), perfect, float(r["verb_nll"])))
            partials = analysis.pop(check)
            if stage == "validation":
                analysis_seconds += float(partials[0]["analysis_seconds"])
                peak = max(peak, int(partials[0]["analysis_rss_kib"]))
            for i, item in zip(range(24), partials, strict=True):
                complete = all(a["target"].split()[0] == a["continuation"].split()[0]
                               for a in rows[4*i:4*i+4])
                case = separate([float(item[k]) for k in "abcd"], complete)[0]
                if (int(item["square"]) != i or case != item["case"]
                        or not 0 <= float(item["max_error"]) <= 2e-5):
                    raise ValueError("inconsistent decision boundary")
                if stage == "validation":
                    counts[arm].update([case])
    if runs or analysis or outputs:
        raise ValueError("unmatched runs, measurements or answers")
    for arm in ARMS:
        print(arm, scores[arm], counts[arm])
    print("seconds", elapsed, "analysis", analysis_seconds, "peak KiB", peak)
    print("best and qualification", selection(scores))
    return selection(scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prefix", type=Path)
    source.add_argument("--resume", type=Path)
    source.add_argument("--report", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    if args.resume:
        if not args.output:
            parser.error("--resume requires --output")
        train_tails(args.output, args.resume, args.jobs)
    elif args.prefix:
        prefix(args.prefix, args.jobs)
    else:
        report(args.report)
