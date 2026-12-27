"""Check the replication threshold before evaluating untouched location combinations."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import argparse
import hashlib
import shutil
import subprocess
import tempfile

import direct_frozen_binding as frozen
from direct_order import INTERVAL, report as validation
from direct_data import read
from direct_stories import measure, write

SEEDS = (14701, 14702, 14703)
TRAINING = frozen.ROOT / "direct-binding-blocks"
REPLAY = frozen.ROOT / "direct-binding-blocks-replay"


def subdir(seed):
    return Path() if seed == SEEDS[0] else Path(str(seed))


def qualify(training, replay):
    selected, first = validation(training, INTERVAL)
    if first[selected][0] < 34 or selected == "mixed":
        raise ValueError("the selection did not identify a qualifying alternative")
    grid = [key for key in INTERVAL if key[0] in ("mixed", selected)]
    archives, totals = {}, []
    for seed in SEEDS:
        source, reference = training/subdir(seed), replay/subdir(seed)
        scores = first if seed == SEEDS[0] else validation(source, grid, seed)[1]
        totals.append(scores[selected][0])
        frozen.audit(reference, source)
        for r in read(reference / "results.tsv"):
            if r["stage"] == "validation" and r["arm"] in ("mixed", selected):
                archives[seed, r["arm"]] = r["sha256"]
    if len(archives) != 6 or len(set(archives.values())) != 6:
        raise ValueError("six distinct trained graphs required")
    print("selected", selected, "replication", totals)
    if min(totals) < 34:
        print("No held-out evaluation. A replication missed the declared minimum.")
        return None
    return selected, archives


def run(directory, models, archives, jobs):
    subprocess.run(["cargo", "build", "--release", "--locked", "--example", "neural_signal",
                    "--features", "checkpoint"], check=True)
    binary = directory / "neural_signal"
    shutil.copy("target/release/examples/neural_signal", binary)
    files = {k: models/str(k[0])/f"{k[1]}-interval.nvt" for k in archives}
    if any(hashlib.sha256(f.read_bytes()).hexdigest() != archives[k] for k, f in files.items()):
        raise ValueError("a trained graph differs from its validation replay")

    def evaluate(key):
        seed, arm = key
        path = directory / f"{seed}-{arm}.tsv"
        detail = path.with_suffix(".free")
        seconds, peak = measure(binary, ["--binding-load", "--replay", "test", files[key], detail], path)
        meta = dict(seed=seed, arm=arm, sha256=archives[key])
        return ([dict(**meta, **r, elapsed_seconds=f"{seconds:.6f}", peak_rss_kib=peak) for r in read(path)],
                [dict(**meta, **r) for r in read(detail)])

    with ThreadPoolExecutor(jobs) as pool:
        results = list(pool.map(evaluate, archives))
    write(directory / "results.tsv", [r for scores, _ in results for r in scores])
    write(directory / "free.tsv", [r for _, output in results for r in output])


def animals(rows):
    return {frozenset(r["prompt"].split()[i] for i in (5, 11)) for r in rows}


def verdict(selected, baseline):
    if len(selected) != 3 or len(baseline) != 3:
        raise ValueError("require all three starts")
    delta = [a-b for a, b in zip(selected, baseline)]
    return min(selected) >= 34, min(delta) > 0 and sum(delta) >= 15


def correct_sets(group):
    """Match the two questions by their text, independently of the row numbering."""
    answered = defaultdict(dict)
    for r in group:
        prompt = r["prompt"].split()
        scene, query = tuple(prompt[:-3]), prompt[-2]
        if (prompt[-3::2] != ["Vom", "her"] or query in answered[scene]
                or prompt[5] == prompt[11] or set((prompt[2], prompt[8])) != {"Tor", "Bach"}):
            raise ValueError("invalid or duplicate question")
        answered[scene][query] = r["target"] == r["continuation"]
    if any(set(questions) != {"Tor", "Bach"} for questions in answered.values()):
        raise ValueError("incomplete question pair")
    complete = {scene for scene, questions in answered.items() if all(questions.values())}
    squares = Counter(frozenset(((p[2], p[5]), (p[8], p[11]))) for p in complete)
    animals = Counter(frozenset((p[5], p[11])) for p in complete)
    return complete, {k for k, n in squares.items() if n == 2}, {k for k, n in animals.items() if n == 4}


def audit(directory, training, selected, archives):
    ref = frozen.grouped(training / "free.tsv", ("arm", "stage"))
    train, valid = (animals(ref[selected, s]) for s in ("fit", "validation"))
    results = frozen.grouped(directory / "results.tsv", ("seed", "arm"))
    free = frozen.grouped(directory / "free.tsv", ("seed", "arm", "stage"))
    expected = set(product(map(str, SEEDS), ("mixed", selected)))
    if set(results) != expected:
        raise ValueError("unexpected held-out comparison")
    scores, prompts, outcomes = {}, {}, defaultdict(list)
    total, peak = 0, 0
    for (seed, arm), pair in results.items():
        if [r["stage"] for r in pair] != ["test", "no-write"]:
            raise ValueError("incomplete ablation")
        if any(pair[0][f] != pair[1][f] for f in ("elapsed_seconds", "peak_rss_kib")):
            raise ValueError("unmatched runs")
        for r in pair:
            group = free.pop((seed, arm, r["stage"]))
            frozen.verify(r, group, prompts)
            test = animals(group)
            sets = correct_sets(group)
            if (len(sets[0]), len(sets[1])) != (int(r["both_queries"]), int(r["all_orders"])):
                raise ValueError("mismatch between word-based and index-based grouping")
            outcomes[arm, r["stage"]].append(sets)
            if (not train.isdisjoint(valid) or not test.isdisjoint(train | valid)
                    or tuple(map(len, (train, valid, test))) != (42, 12, 12)):
                raise ValueError("unexpected overlap in the animal split")
            if r["sha256"] != archives[int(seed), arm] or any(t["sha256"] != r["sha256"] for t in group):
                raise ValueError("model differs from the frozen replay")
        if any(prompts["test", i] != prompts["fit", i] for i in range(96)):
            raise ValueError("different prompts in the ablation")
        total += float(pair[0]["elapsed_seconds"])
        peak = max(peak, int(pair[0]["peak_rss_kib"]))
        scores[int(seed), arm] = int(pair[0]["both_queries"])
        print(seed, arm, "exact", *(r["exact"] for r in pair), "both", *(r["both_queries"] for r in pair),
              "square", *(r["all_orders"] for r in pair), "verb", *(r["verb_nll"] for r in pair))
    if free:
        raise ValueError("unmatched output records")
    actual, base = ([scores[seed, arm] for seed in SEEDS] for arm in (selected, "mixed"))
    success, gain = verdict(actual, base)
    print("held-out", selected, actual, "mixed", base, "threshold", success, "order gain", gain)
    for key, runs in outcomes.items():
        print(key, "solved in all starts", *(len(set.intersection(*sets)) for sets in zip(*runs, strict=True)))
    print("seconds", total, "peak KiB", peak)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, default=TRAINING)
    parser.add_argument("--replay", type=Path, default=REPLAY)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--report", type=Path)
    group.add_argument("--models", type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    choice = qualify(args.training, args.replay)
    if choice is None:
        if args.report or args.models:
            parser.error("held-out comparison not qualified")
        return
    selected, archives = choice
    if args.report:
        return audit(args.report, args.training, selected, archives)
    if args.models:
        directory = Path(tempfile.mkdtemp(prefix="nerva-assignment-"))
        print(directory, flush=True)
        run(directory, args.models, archives, args.jobs)
        audit(directory, args.training, selected, archives)


if __name__ == "__main__":
    main()
