"""Audit matched short/long location courses on the same twelve animals."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import shutil
import subprocess
import tempfile

from direct_binding import check_sentences
from direct_data import read
from direct_signal import measure
from direct_stories import write

GRID = {"mixed": "MMMM", "interleaved": "MMMM", "short-first": "SSLL", "long-first": "LLSS",
        "short-then-mix": "SLMM", "long-then-mix": "LSMM"}
EXTENDED = {name: course + "MMMM" for name, course in GRID.items() if course.endswith("MM")}
CHECKS = [
    "validation-short", "off-short", "validation-long", "off-long", "novel"]


def run(directory, jobs, grid, seed, extended):
    def train(arm):
        path = directory / f"{arm}.tsv"
        detail = path.with_suffix(".free")
        options = ["--extend"] if extended else []
        command = [directory / "run", "--binding-load", "--lengths", *options, arm, str(seed),
                   detail, path.with_suffix(".nvt")]
        rows = measure(command, path, {})
        return rows, [dict(arm=arm, seed=seed, **r) for r in read(detail)]
    with ThreadPoolExecutor(jobs) as pool:
        records = list(pool.map(train, grid))
    write(directory / "results.tsv", [r for rows, _ in records for r in rows])
    write(directory / "free.tsv", [r for _, rows in records for r in rows])


def budget(course, q):
    size = len(course)
    transition = {4: 3, 8: 6}[size]
    phase = "Development" if q <= 2 else "Consolidation" if q <= transition else "FineTuning"
    targets = sum({"S": 25, "L": 31, "M": 28}[c] for c in course[:q]) * 3024 * 12
    return phase, targets


def report(directory, grid=GRID, seed=14701):
    periods, = {len(course) for course in grid.values()}
    stages = ["fit-short", "fit-long"] * (periods+1) + CHECKS
    prefix_metrics = {}
    if periods == 8 and seed == 14701:
        old = Path(__file__).resolve().parents[1] / "direct-binding-lengths" / "results.tsv"
        for row in read(old):
            if row["arm"] in grid and int(row["updates"]) <= 9072:
                key = row["arm"], row["updates"], row["stage"]
                prefix_metrics[key] = tuple(row[k] for k in ("nll", "verb_nll", "teacher1", "teacher2"))
        if len(prefix_metrics) != len(grid)*8:
            raise ValueError("shorter experiment is incomplete")
    groups, outputs, prompts, base, scores = defaultdict(list), defaultdict(list), {}, {}, {}
    for r in read(directory / "results.tsv"):
        groups[r["arm"]].append(r)
    for r in read(directory / "free.tsv"):
        if r["seed"] != str(seed):
            raise ValueError("unexpected generation seed")
        outputs[r["arm"], r["stage"]].append(r)
    if set(groups) != set(grid):
        raise ValueError("unmatched trials")
    for arm in grid:
        group = groups[arm]
        if [r["stage"] for r in group] != stages:
            raise ValueError("incomplete measurements")
        for index, r in enumerate(group):
            q = min(periods, index // 2)
            phase, targets = budget(grid[arm], q)
            stage = r["stage"]
            n = 336 if stage.startswith("fit-") else 96
            if ((int(r["updates"]), int(r["rows"]), int(r["train_targets"]), r["phase"],
                 r["vocab"], int(r["seed"])) != (q * 3024, n, targets, phase, "109", seed)
                    or any(not 0 <= float(r[k]) < math.inf for k in ("train_seconds", "nll", "verb_nll"))
                    or not all(0 <= int(r[k]) <= n for k in ("teacher1", "teacher2"))):
                raise ValueError("changed stage or budget")
            key = ("" if q == 0 else "mixed" if arm == "mixed" else "gate27", grid[arm][:q], stage)
            values = tuple(r[k] for k in ("nll", "verb_nll", "teacher1", "teacher2"))
            if base.setdefault(key, values) != values:
                raise ValueError("identical training prefix no longer yields identical metrics")
            if q <= 3 and periods == 8 and seed == 14701:
                if prefix_metrics.pop((arm, r["updates"], stage)) != values:
                    raise ValueError("first 9072 updates disagree with shorter training")
            if q != periods:
                continue
            rows = outputs.pop((arm, stage))
            short = stage.endswith("-short")
            check_sentences(rows, r, prompts, query=2, length=16 if short else 22)
            prefix = "fit" if n == 336 else "validation"
            for i, row in enumerate(rows):
                p = row["prompt"].split()
                phrase = ("Über dem Tal liegt Nebel ." if stage == "novel"
                          else "Auf dem Weg raschelt Laub .")
                paired = prompts[f"{prefix}-short", i]
                if p != paired[:13] + ([] if short else phrase.split()) + paired[13:]:
                    raise ValueError("short and long contexts disagree")
        a, off_a, b, off_b, novel = group[-5:]
        pairs = int(a["both_queries"]), int(b["both_queries"])
        scores[arm] = min(pairs), sum(pairs), -sum(float(r["verb_nll"]) for r in (a, b))/2
        print(arm, "train", [r["both_queries"] for r in group[-7:-5]], "validation", pairs,
              "no-write", [r["both_queries"] for r in (off_a, off_b)], "novel", novel["both_queries"])
    if outputs:
        raise ValueError("extraneous output")
    fit = {frozenset((p[5], p[11])) for (s, _), p in prompts.items() if s == "fit-short"}
    valid = {frozenset((p[5], p[11])) for (s, _), p in prompts.items() if s == "validation-short"}
    if len(fit) != 42 or len(valid) != 12 or not fit.isdisjoint(valid):
        raise ValueError("repeated or leaking animal pairs")
    winner = max(scores, key=scores.get)
    print("best", winner, "replicate", scores[winner][0] >= 34)
    print("seconds", sum(float(g[-1]["elapsed_seconds"]) for g in groups.values()),
          "peak KiB", max(int(g[-1]["peak_rss_kib"]) for g in groups.values()))
    return winner, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--extend", action="store_true")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--replicate", type=Path)
    parser.add_argument("--seed", type=int, default=14701)
    args = parser.parse_args()
    grid = EXTENDED if args.extend else GRID
    if args.replicate:
        if args.seed not in (14702, 14703):
            parser.error("replication requires a fresh seed")
        best, scores = report(args.replicate, grid)
        if scores[best][0] < 34:
            raise ValueError("replication threshold not met")
        grid = {key: v for key, v in grid.items() if key in ("mixed", best)}
    elif args.seed != 14701:
        parser.error("fresh seeds require the selection results")
    if args.report:
        return report(args.report, grid, args.seed)
    subprocess.run(["cargo", "build", "--release", "--locked", "--features",
                    "checkpoint", "--example", "neural_signal"], check=True)
    directory = Path(tempfile.mkdtemp(prefix="nerva-lengths-"))
    print(directory, flush=True)
    shutil.copy("target/release/examples/neural_signal", directory / "run")
    run(directory, args.jobs, grid, args.seed, args.extend)
    report(directory, grid, args.seed)


if __name__ == "__main__":
    main()
