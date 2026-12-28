"""Reproduce the fixed-port pulse, temperature and input strength comparison."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean
import argparse
import hashlib
import math
import shutil
import subprocess
import tempfile

import direct_library as lib
from direct_signal import measure
from direct_data import read
from direct_stories import write

GRID = tuple(product((4, 3), (.02, .08, .16), (1, 4)))
BASE = GRID[0]
PHASES = ("Development", "Development", "Consolidation", "FineTuning")


def plan(winner):
    if winner is None:
        return (14821,), GRID
    if winner not in GRID or winner == BASE:
        raise ValueError("unrecognized alternative")
    return (14822, 14823, 14824), (BASE, winner)


def name(seed, drive):
    ticks, temperature, gain = drive
    return f"drive-{seed}-{ticks}-{temperature}-{gain}"


def run(directory, books, export, jobs, winner):
    arms = [(seed, name(seed, d), ["--drive", *map(str, d)]) for seed, d in product(*plan(winner))]
    train(directory, books, export, jobs, arms)


def train(directory, books, export, jobs, arms):
    """Run comparisons on a common CPU graph and four-block updates."""
    lib.verify_files(books, False)
    subprocess.run(["cargo", "build", "--release", "--locked", "--example", "neural_signal",
                    "--features", "checkpoint"], check=True)
    export.mkdir(parents=True, exist_ok=False)
    binary = export.resolve() / "neural_signal"
    shutil.copy("target/release/examples/neural_signal", binary)

    def trial(key):
        seed, stem, flags = key
        path = directory / (stem + ".tsv")
        archive = export / (stem + ".nvt")
        cmd = [binary, "--library", *flags, "--passes", "1", "4", str(seed),
               "526", "2", "loop", "interleaved", "validation", books, archive]
        records = measure(cmd, path, dict(backend="cpu"))
        metadata = dict(sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                        model_bytes=archive.stat().st_size)
        rows = [dict(**r, **metadata) for r in records]
        write(path.with_suffix(".meta"), rows)
        return rows

    with ThreadPoolExecutor(jobs) as pool:
        rows = [r for result in pool.map(trial, arms) for r in result]
    write(directory / "results.tsv", rows)


def validate(key, rows):
    if [(int(r["updates"]), int(r["book"])) for r in rows] != list(product(lib.STEPS, lib.VALID)):
        raise ValueError("missing or duplicate book scores")
    for field in ("sha256", "model_bytes", "peak_rss_kib", "elapsed_seconds", "weight_budget"):
        if len({r[field] for r in rows}) != 1:
            raise ValueError("inconsistent run metadata")
    for i, r in enumerate(rows):
        if (r["backend"] != "cpu" or r["phase"] != PHASES[i//3] or r["stage"] != "validation"
                or r["scale"] != "loop" or r["strategy"] != "interleaved"
                or (int(r["cells"]), int(r["k"]), int(r["unique"])) != (526, 2, 16384)
                or int(r["train_targets"]) != int(r["updates"]) * 88 or int(r["scored"]) != 5632
                or not 0 <= int(r["hits"]) <= 5632 or not 0 <= float(r["nll"]) < math.inf
                or not 0 <= float(r["train_seconds"]) <= float(r["elapsed_seconds"]) < math.inf
                or not math.isfinite(float(r["memory"])) or not 0 < float(r["weight_budget"]) < math.inf
                or int(r["peak_rss_kib"]) <= 0 or int(r["model_bytes"]) <= 0):
            raise ValueError(f"unmatched trial {key}")


def assess(losses, hits, winner=None):
    seeds, drives = plan(winner)
    selected = winner or min(GRID[1:], key=lambda d: (losses[14821, d], -hits[14821, d], *d))
    gains = [losses[s, BASE]-losses[s, selected] for s in seeds]
    return selected, gains, min(gains) > 0 and mean(gains) >= .02


def profile(r):
    return int(r["ticks"]), float(r["temperature"]), int(r["input_gain"])


def audit(directory, winner=None):
    return audit_fixed(directory, winner, plan, profile, name, assess)


def audit_fixed(directory, winner, plan, profile, name, assess, check=None):
    """Match the full four-stage result matrix for graph-only variations."""
    seeds, drives = plan(winner)
    groups = defaultdict(list)
    for r in read(directory / "results.tsv"):
        groups[int(r["seed"]), profile(r)].append(r)
    if set(groups) != set(product(seeds, drives)):
        raise ValueError("wrong comparison")
    hashes, losses, hits = set(), {}, {}
    elapsed, peak = 0, 0
    for key in product(seeds, drives):
        rows = groups[key]
        validate(key, rows)
        if check:
            check(key, rows)
        final = rows[-3:]
        digest = final[0]["sha256"]
        if len(bytes.fromhex(digest)) != 32 or digest in hashes:
            raise ValueError("missing or repeated graph")
        hashes.add(digest)
        losses[key] = mean(float(r["nll"]) for r in final)
        hits[key] = sum(int(r["hits"]) for r in final)
        elapsed += float(final[0]["elapsed_seconds"])
        peak = max(peak, int(final[0]["peak_rss_kib"]))
        print(name(*key), f"{losses[key]:.6f}", hits[key], final[0]["weight_budget"], final[0]["memory"])
    selected, gains, passed = assess(losses, hits, winner)
    print("seconds", elapsed, "peak KiB", peak)
    print("selected", selected, "gain", lib.fmt(gains), "passed", passed)
    return selected, passed


def study_main(description, prefix, run, audit):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--books", type=Path, default=Path("../../Messungen/token-text/gutenberg-expanded"))
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--replicate", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--report", type=Path)
    group.add_argument("--export-dir", type=Path)
    args = parser.parse_args()
    winner = None
    if args.replicate:
        winner, passed = audit(args.replicate)
        if not passed:
            raise ValueError("insufficient gain for replication")
    if args.report:
        return audit(args.report, winner)
    directory = Path(tempfile.mkdtemp(prefix=f"nerva-{prefix}-"))
    print(directory, flush=True)
    run(directory, args.books, args.export_dir, args.jobs, winner)
    audit(directory, winner)


if __name__ == "__main__":
    study_main(__doc__, "drive", run, audit)
