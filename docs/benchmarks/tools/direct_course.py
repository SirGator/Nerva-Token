"""Audit matched curricula at the original 192 full-length validation prompts."""
from collections import defaultdict
from pathlib import Path
import argparse
import math
import shutil
import subprocess
import tempfile

from direct_binding import check_sentences
from direct_cross import confusion, run
from direct_data import read

GRID = ("long-long", "short-long", "long-short", "mixed", "matched", "contrast")
BUDGET = {
    "long-long": (124, 124, 124, 124),
    "long-short": (124, 124, 100, 100),
    "mixed": (112, 112, 112, 112),
}


PERIODS = {f"short-long-{t}": t for t in (2, 3, 6)}


DYNAMICS = {
    f"short-long-3-{n}-{k}-{memory}": (n, k, memory)
    for n, k, profiles in [
        (1000, 1, ("local", "input", "core", "spread")),
        (474, 1, ("shared", "spread")),
        (1000, 2, ("shared", "spread")),
        (474, 2, ("shared", "spread")),
    ]
    for memory in profiles
}


def query_effect(rows):
    changed, correct = 0, 0
    for i, row in enumerate(rows):
        if i & 4:
            continue
        a, b = [rows[j]["continuation"].split()[:1] for j in (i, i ^ 4)]
        changed += a != b
        correct += a == row["target"].split()[:1] and b == rows[i ^ 4]["target"].split()[:1]
    return changed, correct


SQUARES = {
    f"{arm}-{period}": (period, arm)
    for period in (3, 6)
    for arm in ("four", "four-pairs", "four-joint", "four-sharp", "four-strong")
}


def report(directory, periods=False, dynamics=False, squares=False):
    if squares:
        grid = tuple(SQUARES)
    elif dynamics:
        grid = tuple(DYNAMICS)
    elif periods:
        grid = tuple(PERIODS)
    else:
        grid = GRID
    groups, replies = defaultdict(list), defaultdict(list)
    for row in read(directory / "results.tsv"):
        groups[row["order"]].append(row)
    for r in read(directory / "free.tsv"):
        if (r["seed"], r["emphasis"]) != ("14701", "8"):
            raise ValueError("unexpected reply label")
        replies[r["order"], r["stage"]].append(r)
    if set(groups) != set(grid):
        raise ValueError("unexpected curriculum grid")
    starts, scores, prompts = set(), {}, {}
    base = Path(__file__).resolve().parents[1] / "direct-binding/free.tsv"
    for r in read(base):
        if r["stage"] == "validation":
            prompts["validation", int(r["row"])] = r["prompt"].split()
    if dynamics:
        old = base.parent.parent / "direct-binding-period"
        ref = next(r for r in read(old / "results.tsv") if r["order"] == "short-long-3")
        local = groups["short-long-3-1000-1-local"][0]
        if any(local[k] != ref[k] for k in ("nll", "verb_nll", "teacher1", "teacher2")):
            raise ValueError("the two memory parameterizations start differently")
        replies3 = [r for r in read(old / "free.tsv") if r["order"] == "short-long-3"
                    and r["stage"] == "validation"]
        print("short-long-3 changed, correct", query_effect(replies3))
    if squares:
        reference = {int(r["order"].rsplit("-", 1)[-1]): (r["nll"], r["verb_nll"])
                     for r in read(base.parent.parent / "direct-binding-period/results.tsv")
                     if r["updates"] == "0"}
    for arm in grid:
        rows = groups[arm]
        if [r["stage"] for r in rows] != ["validation"] * 5 + ["familiar", "no-write", "short"]:
            raise ValueError("invalid stages")
        starts.add((rows[0]["nll"], rows[0]["verb_nll"]))
        if squares and (rows[0]["nll"], rows[0]["verb_nll"]) != reference[SQUARES[arm][0]]:
            raise ValueError(f"{arm} did not start at the expected graph")
        if periods:
            print(arm, "training ticks", PERIODS[arm] * int(rows[-1]["train_targets"]))
        budget = BUDGET.get(arm, (100, 100, 124, 124))
        for i, r in enumerate(rows):
            j = min(4, i)
            phase = "Development" if j <= 1 else "Consolidation" if j == 2 else "FineTuning"
            if ((r["seed"], r["emphasis"], r["vocab"], r["backend"]) != ("14701", "8", "109", "cpu")
                    or int(r["updates"]) != 768 * j or r["phase"] != phase or int(r["rows"]) != 192
                    or int(r["train_targets"]) != sum(budget[:j]) * 768
                    or any(not 0 <= float(r[k]) < math.inf for k in ("nll", "verb_nll", "train_seconds"))
                    or any(not 0 <= int(r[k]) <= 192 for k in ("teacher1", "teacher2"))):
                raise ValueError(f"invalid budget for {arm} after stage {j}")
            if i >= 4:
                sample = replies.pop((arm, r["stage"]))
                check_sentences(sample, r, prompts)
                if r["stage"] == "short":
                    for k, s in enumerate(sample):
                        full = prompts["validation", k]
                        if s["prompt"].split() != full[:13] + full[19:]:
                            raise ValueError("changed short prompt")
                if (dynamics or squares) and r["stage"] == "validation":
                    print(arm, "changed, correct", query_effect(sample))
                print(arm, r["stage"], r["nll"], r["verb_nll"], confusion(sample))
        scores[arm] = -int(rows[4]["both_queries"]), -int(rows[4]["exact"]), float(rows[4]["verb_nll"])
    if replies or (grid == GRID and len(starts) != 1):
        raise ValueError("extraneous answers or changed initial graph")
    best = min(grid, key=scores.get)
    print("best", best, "replicate", -scores[best][0] >= 68)
    print("sum seconds", sum(float(g[-1]["elapsed_seconds"]) for g in groups.values()),
          "peak KiB", max(int(g[-1]["peak_rss_kib"]) for g in groups.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--report", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dynamics", action="store_true", help="compare time constants and path counts")
    mode.add_argument("--squares", action="store_true", help="compare crossed losses in identical batches")
    mode.add_argument("--periods", action="store_true", help="run the 2, 3 and 6 step follow-up")
    opt = parser.parse_args()
    if opt.report:
        report(opt.report, opt.periods, opt.dynamics, opt.squares)
        return
    subprocess.run(["cargo", "build", "--release", "--locked", "--example", "neural_signal",
                    "--features", "checkpoint"], check=True)
    directory = Path(tempfile.mkdtemp(prefix="nerva-course-"))
    print(directory, flush=True)
    shutil.copy("target/release/examples/neural_signal", directory / "run")
    if opt.squares:
        run(directory, opt.jobs, tuple(SQUARES), {k: v[0] for k, v in SQUARES.items()},
            courses={k: v[1] for k, v in SQUARES.items()})
    elif opt.dynamics:
        run(directory, opt.jobs, tuple(DYNAMICS), dict.fromkeys(DYNAMICS, 3), DYNAMICS)
    elif opt.periods:
        run(directory, opt.jobs, tuple(PERIODS), PERIODS)
    else:
        run(directory, opt.jobs, GRID)
    report(directory, opt.periods, opt.dynamics, opt.squares)


if __name__ == "__main__":
    main()
