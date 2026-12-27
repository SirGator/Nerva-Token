"""Hold the spoken answers fixed while simplifying location and question order."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import math
from pathlib import Path
import shutil
import subprocess
import tempfile

from direct_binding import check_sentences
from direct_data import read
from direct_signal import measure
from direct_stories import write

GRID = list(product(("scene", "query", "first", "last"), ("all", "half")))


PRACTICE = [(arm, "practice") for arm in ("mixed", "gate", "brook", "blocks", "alternate", "fade")]


INTERVAL = [(arm, "interval") for arm in
            ("mixed", "gate27", "gate54", "gate108", "brook27", "brook54", "brook108")]


def run(directory, jobs, grid, seed=14701):
    def train(key):
        arm, duration = key
        path = directory / f"{arm}-{duration}.tsv"
        detail = path.with_suffix(".free")
        command = [directory / "run", "--binding-load", "--order", arm, duration,
                   str(seed), "12", "short", detail, path.with_suffix(".nvt")]
        tags = dict(arm=arm, duration=duration)
        rows = measure(command, path, tags)
        return rows, [dict(**tags, **r) for r in read(detail)]
    with ThreadPoolExecutor(jobs) as pool:
        records = list(pool.map(train, grid))
    write(directory / "results.tsv", [r for rows, _ in records for r in rows])
    write(directory / "free.tsv", [r for _, rows in records for r in rows])


def match(arm, row):
    p = row["prompt"].split()
    if arm == "scene":
        return p[2] == "Tor"
    if arm == "query":
        return p[-2] == "Tor"
    return p[2 if arm == "first" else 8] == p[-2]


def report(directory, grid=GRID, seed=14701):
    interval = all(mode == "interval" for _, mode in grid)
    practice = grid == PRACTICE or interval
    scale = 8 if interval else 4 if practice else 1
    groups, outputs, prompts = defaultdict(list), defaultdict(list), {}
    for r in read(directory / "results.tsv"):
        groups[r["arm"], r["duration"]].append(r)
    for r in read(directory / "free.tsv"):
        outputs[r["arm"], r["duration"], r["stage"]].append(r)
    if set(groups) != set(grid):
        raise ValueError("unmatched trials")
    starts, dev, scores, simple = set(), {}, {}, {}
    for key in grid:
        arm, duration = key
        group = groups[key]
        stages = ["fit"] * 5 + ["no-write", "length", "novel", "validation"]
        if [r["stage"] for r in group] != stages:
            raise ValueError("incomplete measurements")
        starts.add((group[0]["nll"], group[0]["verb_nll"]))
        for index, r in enumerate(group):
            i = min(4, index) * 378
            if practice:
                gates = int(r["gate_first_rows"])
                expected = {"gate": 54432, "brook": 18144}.get(arm, 36288)
                if interval:
                    expected = 72576
                if (arm == "fade" and not 36288 < gates < 54432
                        or arm != "fade" and gates != expected):
                    raise ValueError("unbalanced location exposure")
            phase = "Development" if i <= 756 else "Consolidation" if i <= 1134 else "FineTuning"
            stage = r["stage"]
            n = 96 if stage == "validation" else 336
            if ((int(r["updates"]), int(r["rows"]), int(r["train_targets"]), r["phase"], r["vocab"],
                 r["seed"], r["animals"], r["frame"]) != (i * scale, n, i * 300 * scale, phase, "109", str(seed), "12", "short")
                    or any(not 0 <= float(r[k]) < math.inf for k in ("train_seconds", "nll", "verb_nll"))):
                raise ValueError("changed stage or budget")
            if i <= 756 and dev.setdefault((arm, i), r["nll"]) != r["nll"]:
                raise ValueError("different development trajectory")
            if i < 1512:
                continue
            rows = outputs.pop(key + (stage,))
            length = 22 if stage in ("length", "novel") else 16
            check_sentences(rows, r, prompts, query=2, length=length)
            if stage != "validation":
                continue
            if practice:
                scores[arm] = int(r["both_queries"]), int(r["exact"]), -float(r["verb_nll"])
                print(arm, "Tor first", gates, "fit", group[4]["both_queries"],
                      "validation", r["both_queries"], r["exact"], "all orders", r["all_orders"],
                      "verb", r["verb_nll"])
                continue
            seen = [x for x in rows if match(arm, x)]
            if len(seen) != 48:
                raise ValueError("unbalanced conditions")
            hits = sum(x["continuation"] == x["target"] for x in seen)
            if duration == "all":
                simple[arm] = hits
            else:
                scores[arm] = int(r["both_queries"]), int(r["exact"]), -float(r["verb_nll"])
            print(key, "fit", group[4]["both_queries"], "validation", hits, int(r["exact"]) - hits,
                  "both", r["both_queries"], "all orders", r["all_orders"], "verb", r["verb_nll"])
    if outputs or len(starts) != 1:
        raise ValueError("extraneous output or unmatched initialization")
    winner = max(scores, key=scores.get)
    if interval and seed == 14701:
        saved = Path(__file__).resolve().parents[1] / "direct-binding-practice" / "results.tsv"
        old = next(r for r in read(saved) if r["arm"] == "blocks" and r["updates"] == "3024")
        trial = groups["gate54", "interval"][1]
        if any(old[k] != trial[k] for k in ("nll", "verb_nll", "teacher1", "teacher2")):
            raise ValueError("the first 3,024 updates no longer reproduce the previous course")
    if not practice:
        print("relative orders >=43", min(simple["first"], simple["last"]) >= 43)
    print("best", winner, "replicate", scores[winner][0] >= 34)
    print("seconds", sum(float(g[-1]["elapsed_seconds"]) for g in groups.values()),
          "peak KiB", max(int(g[-1]["peak_rss_kib"]) for g in groups.values()))


    return winner, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--jobs", type=int, default=5)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--practice", action="store_true")
    choice.add_argument("--interval", action="store_true")
    parser.add_argument("--replicate", type=Path)
    parser.add_argument("--seed", type=int, default=14701)
    args = parser.parse_args()
    grid = INTERVAL if args.interval else PRACTICE if args.practice else GRID
    if args.replicate:
        if not args.interval or args.seed not in (14702, 14703):
            parser.error("replication requires an interval study and a fresh seed")
        best, scores = report(args.replicate, INTERVAL)
        if scores[best][0] < 34:
            raise ValueError("replication threshold not met")
        grid = [key for key in INTERVAL if key[0] in ("mixed", best)]
    elif args.seed != 14701:
        parser.error("fresh seeds require the selection results")
    if args.report:
        return report(args.report, grid, args.seed)
    subprocess.run(["cargo", "build", "--release", "--locked", "--features",
                    "checkpoint", "--example", "neural_signal"], check=True)
    directory = Path(tempfile.mkdtemp(prefix="nerva-order-"))
    print(directory, flush=True)
    shutil.copy("target/release/examples/neural_signal", directory / "run")
    run(directory, args.jobs, grid, args.seed)
    report(directory, grid, args.seed)


if __name__ == "__main__":
    main()
