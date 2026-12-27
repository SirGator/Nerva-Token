"""Reproduce the two-site comparison and verify unrestricted answers against both queries."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import math
from pathlib import Path
import shutil
import subprocess
import tempfile

from direct_data import read
from direct_signal import measure
from direct_stories import write

GRID = list(product(["random", "quartet"], ["1", "8"]))
COUNTS = ("free1", "free2", "exact", "both_queries", "all_orders")
ANIMALS = dict(zip("Hund Kater Hahn Frosch Rabe Spatz Wolf Esel Specht Löwe Bär Uhu".split(),
                   "bellt miaut kräht quakt krächzt tschilpt heult schreit klopft brüllt brummt ruft".split()))


def check_sentences(details, summary, prompts, *, query=4, length=None):
    n = int(summary["rows"])
    stage = summary["stage"]
    if len(details) != n or len({r["prompt"] for r in details}) != n:
        raise ValueError(f"incomplete or repeated prompt at {stage}")
    exact, verbs, predicted = [], [0, 0], []
    if length is None:
        length = 16 if stage == "short" else 22
    for i, row in enumerate(details):
        prompt = row["prompt"].split()
        target = row["target"].split()
        out = row["continuation"].split()
        key = (("fit" if query == 2 else "validation") if stage == "no-write" else stage, i)
        if (int(row["row"]) != i or len(prompt) != length or len(target) != 10
                or len(out) > 10 or not out or (len(out) < 10 and out[-1] != "</s>")
                or "</s>" in out[:-1] or prompt[0] != "<s>"
                or prompts.setdefault(key, prompt) != prompt):
            raise ValueError(f"unmatched prompt or truncated output at {stage}, {i}")
        animals = {prompt[k-3]: prompt[k] for k in (5, 11)}
        a = prompt[-2]
        b = "Tor" if a == "Bach" else "Bach"
        if set(animals) != {"Tor", "Bach"} or a not in animals:
            raise ValueError("invalid input sites")
        expected = [ANIMALS[animals[a]], "es", ".", "Vom", b, "her", ANIMALS[animals[b]], "es", ".", "</s>"]
        if target != expected:
            raise ValueError(f"incorrect data label for {stage}, {i}")
        for j, index in enumerate((0, 6)):
            verbs[j] += int(len(out) > index and out[index] == target[index])
        exact.append(out == target)
        predicted.append((out[0], out[6] if len(out) > 6 else ""))
    both = sum(exact[i] and exact[i ^ query] for i in range(n) if i & query == 0)
    all_orders = sum(all(exact[i ^ (k * query)] for k in range(4)) for i in range(n) if i & (3 * query) == 0)
    if tuple(int(summary[f]) for f in COUNTS) != (*verbs, sum(exact), both, all_orders):
        raise ValueError("reported free generation counts do not match the answer file")
    unchanged = sum(predicted[i] == predicted[i ^ query] for i in range(n) if i & query == 0)
    return unchanged, Counter(x[0] for x in predicted).most_common(1)


def report(directory):
    runs = {(a, w): [] for a, w in GRID}
    details = defaultdict(list)
    for row in read(directory / "free.tsv"):
        details[(row["order"], row["emphasis"], row["stage"])].append(row)
        if row["seed"] != "14701":
            raise ValueError("unexpected generation seed")
    for row in read(directory / "results.tsv"):
        n = int(row["updates"])
        phase = "Development" if n <= 384 else "Consolidation" if n <= 768 else "FineTuning"
        if (row["phase"] != phase or int(row["train_targets"]) != n * 124
                or (row["seed"], row["vocab"], row["rows"], row["backend"]) != ("14701", "109", "192", "cpu")
                or any(not 0 <= float(row[k]) < math.inf for k in ("nll", "verb_nll", "train_seconds"))
                or any(not 0 <= int(row[k]) <= 192 for k in ("teacher1", "teacher2"))):
            raise ValueError("unmatched controls")
        runs[(row["order"], row["emphasis"])].append(row)
    starts = set()
    prompts = {}
    score = {}
    for key, group in runs.items():
        sequence = [("validation", i * 384) for i in range(5)] + [("familiar", 1536), ("no-write", 1536)]
        if [(r["stage"], int(r["updates"])) for r in group] != sequence:
            raise ValueError(f"bad phase curve at {key}")
        starts.add((group[0]["nll"], group[0]["verb_nll"]))
        for r in group[4:]:
            same, mode = check_sentences(details.pop((*key, r["stage"])), r, prompts)
            print(*key, r["stage"], "nll", r["nll"], "verbs", r["verb_nll"], r["teacher1"],
                  r["teacher2"], "free", *[r[k] for k in COUNTS], "unchanged", same, "mode", mode)
        row = group[4]
        score[key] = (-int(row["both_queries"]), -int(row["exact"]), float(row["verb_nll"]))
    if details or len(starts) != 1:
        raise ValueError("unexpected response set or unmatched initial graph")
    best = min(GRID, key=score.get)
    print("seconds", sum(float(group[-1]["elapsed_seconds"]) for group in runs.values()),
          "peak KiB", max(int(group[-1]["peak_rss_kib"]) for group in runs.values()))
    print("best validation", best, "replicate", -score[best][0] >= 0.7 * 96)


def run(directory, jobs):
    def train(job):
        mode, weight = job
        path = directory / f"14701-{mode}-{weight}.tsv"
        detail = path.with_suffix(".free")
        command = [directory / "run", "--binding", "14701", mode, weight, "validation",
                   detail, path.with_suffix(".nvt")]
        rows = measure(command, path, dict(backend="cpu"))
        return rows, [dict(seed="14701", order=mode, emphasis=weight, **r) for r in read(detail)]

    with ThreadPoolExecutor(jobs) as pool:
        records = list(pool.map(train, GRID))
    write(directory / "results.tsv", [r for rows, _ in records for r in rows])
    write(directory / "free.tsv", [r for _, rows in records for r in rows])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--report", type=Path)
    opt = parser.parse_args()
    if opt.report:
        report(opt.report)
        return
    subprocess.run(["cargo", "build", "--release", "--locked", "--example", "neural_signal",
                    "--features", "checkpoint"], check=True)
    directory = Path(tempfile.mkdtemp(prefix="nerva-binding-"))
    print(directory, flush=True)
    shutil.copy("target/release/examples/neural_signal", directory / "run")
    run(directory, opt.jobs)
    report(directory)


if __name__ == "__main__":
    main()
