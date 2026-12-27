"""Reproduce the direct multi-book selection and independent confirmation."""
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean
import argparse
import csv
import hashlib
import math
import os
import shutil
import subprocess
import tempfile
import time

import direct_balance
from direct_data import read
from direct_stories import write

ROOT = Path(__file__).resolve().parents[1]
TRAIN = (11, 16, 1342, 1661, 514, 74, 84, 2600)
VALID = (12, 45, 36)
TEST = (46, 76, 345, 98)
STRATEGIES = ("single", "diverse", "full", "interleaved", "blocked")
STEPS = (0, 1024, 2048, 4096)


def plan(winner):
    if winner is None:
        return STRATEGIES, range(14801, 14804), VALID, "validation"
    if winner not in STRATEGIES:
        raise ValueError("unrecognized selection")
    return tuple(dict.fromkeys(("single", winner))), range(14804, 14807), TEST, "test"


def unique(name):
    return 2048 if name in ("single", "diverse") else 16384


def verify_files(directory, test):
    ids = TRAIN + VALID + (TEST if test else ())
    lines = (ROOT / "direct-library.sha256").read_text().splitlines()
    if [line.split()[1] for line in lines] != [f"pg{i}.raw" for i in TRAIN + VALID + TEST]:
        raise ValueError("unexpected corpus list")
    for line in lines[:len(ids)]:
        digest, name = line.split()
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"source mismatch for {name}")


def measure(command, path, archive):
    """Linux RSS and only the training child's own NVIDIA process samples."""
    start = time.monotonic()
    with path.open("x") as output, tempfile.TemporaryFile(mode="w+") as handle:
        with subprocess.Popen(command, stdout=output) as child:
            with subprocess.Popen(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                   "--format=csv,noheader,nounits", "--loop-ms=500"], stdout=handle) as monitor:
                try:
                    _, status, usage = os.wait4(child.pid, 0)
                    child.returncode = os.waitstatus_to_exitcode(status)
                finally:
                    monitor.terminate()
            if child.returncode:
                raise subprocess.CalledProcessError(child.returncode, command)
        elapsed = time.monotonic() - start
        handle.seek(0)
        samples = [int(v[1]) for v in csv.reader(handle)
                   if len(v) == 2 and v[0] == str(child.pid) and v[1].strip().isdigit()]
    rows = read(path)
    metadata = dict(backend="cuda", elapsed_seconds=f"{elapsed:.6f}", peak_rss_kib=usage.ru_maxrss,
                    samples=len(samples), sampled_peak_mib=max(samples, default="NA"),
                    model_bytes=archive.stat().st_size, sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
    stage = "test" if any(r["stage"] == "test" for r in rows) else "validation"
    last = max(int(r["updates"]) for r in rows)
    loss = mean(float(r["nll"]) for r in rows if int(r["updates"]) == last and r["stage"] == stage)
    print(path.stem, f"{loss:.6f}", f"{elapsed:.2f} s", flush=True)
    return [dict(**r, **metadata) for r in rows]


def fmt(seq):
    return " ".join(f"{n:.6f}" for n in seq)


def audit(directory, graph, winner=None):
    strategies, seeds, books, stage = plan(winner)
    expected = [("validation", step, book) for step, book in product(STEPS, VALID)]
    if winner:
        expected += [(s, 4096, b) for s, b in product(("test", "no-write"), TEST)]
    runs = {key: {} for key in product(strategies, seeds)}
    starts = {}
    metadata = {}
    for row in read(directory / "results.tsv"):
        arm, seed = row["strategy"], int(row["seed"])
        key = arm, seed
        step, book = int(row["updates"]), int(row["book"])
        index = row["stage"], step, book
        phase = "Development" if step <= 1024 else "Consolidation" if step <= 2048 else "FineTuning"
        count = 5632 if row["stage"] == "validation" else 11264
        if (key not in runs or index not in expected or index in runs[key]
                or (int(row["cells"]), int(row["k"]), row["scale"]) != graph
                or int(row["unique"]) != unique(arm) or row["phase"] != phase
                or int(row["train_targets"]) != step * 88 or int(row["scored"]) != count
                or not 0 <= float(row["nll"]) < math.inf or not 0 <= int(row["hits"]) <= count
                or row["backend"] != "cuda" or int(row["model_bytes"]) <= 0
                or not 0 <= float(row["train_seconds"]) <= float(row["elapsed_seconds"]) < math.inf
                or int(row["peak_rss_kib"]) <= 0 or int(row["samples"]) < 1
                or int(row["sampled_peak_mib"]) <= 0 or len(bytes.fromhex(row["sha256"])) != 32):
            raise ValueError(f"invalid trial {key} {index}")
        meta = tuple(row[k] for k in ("elapsed_seconds", "peak_rss_kib", "samples", "sampled_peak_mib",
                                     "model_bytes", "sha256"))
        if metadata.setdefault(key, meta) != meta:
            raise ValueError("different archives or resource records within a run")
        if step == 0 and starts.setdefault((seed, book), (row["nll"], row["hits"])) != (row["nll"], row["hits"]):
            raise ValueError("initial predictions differ between data conditions")
        runs[key][index] = row
    if any(list(values) != expected for values in runs.values()):
        raise ValueError("incomplete learning curves")
    losses = {}
    for arm in strategies:
        selected = [runs[arm, s] for s in seeds]
        curve = [mean(float(run["validation", k, b]["nll"]) for run, b in product(selected, VALID))
                 for k in STEPS]
        by_seed = [mean(float(run[stage, 4096, b]["nll"]) for b in books) for run in selected]
        by_book = [mean(float(run[stage, 4096, b]["nll"]) for run in selected) for b in books]
        hits = sum(int(run[stage, 4096, b]["hits"]) for run, b in product(selected, books))
        losses[arm] = by_seed
        print(arm, "validation", fmt(curve), "gain/100k", (curve[0]-curve[-1])/3.60448)
        print(stage, "mean", mean(by_seed), "starts", fmt(by_seed), "books", fmt(by_book), "hits", hits)
        if winner:
            print("no-write", mean(float(r["no-write", 4096, b]["nll"]) for r, b in product(selected, books)))
    last = [r[expected[-1]] for r in runs.values()]
    print("seconds", sum(float(r["elapsed_seconds"]) for r in last),
          "train", sum(float(r["train_seconds"]) for r in last),
          "peak KiB", max(int(r["peak_rss_kib"]) for r in last),
          "sampled MiB", max(int(r["sampled_peak_mib"]) for r in last))
    controls = defaultdict(list)
    for row in read(directory / "frequencies.tsv"):
        arm, order = row["strategy"], int(row["order"])
        if (arm not in strategies or order not in range(1, 5) or row["stage"] != stage
                or int(row["train_targets"]) != unique(arm) * 22
                or int(row["scored"]) != (11264 if winner else 5632)
                or not 0 <= int(row["hits"]) <= int(row["scored"]) or not 0 <= float(row["nll"]) < math.inf):
            raise ValueError("unmatched frequency model")
        controls[arm, order].append(row)
    for arm in strategies:
        for i in range(1, 5):
            ref = controls[arm, i]
            if tuple(int(r["book"]) for r in ref) != books:
                raise ValueError("missing or duplicate book control")
            nll = mean(float(r["nll"]) for r in ref)
            print(arm, "order", i, "nll", nll, "hits", sum(int(r["hits"]) for r in ref))
            if winner == arm and i > 1:
                losses[i] = [nll] * len(seeds)
    if not winner:
        for i in range(1, 5):
            if len({tuple((r["nll"], r["hits"]) for r in controls[arm, i]) for arm in STRATEGIES[2:]}) != 1:
                raise ValueError("the same source blocks produced different controls")
        choice = min(strategies, key=lambda a: mean(losses[a]))
        print("selected", choice)
        return choice
    for other in ("single", 2, 3, 4):
        print("vs", other, mean(losses[other])-mean(losses[winner]), "confirmed",
              direct_balance.confirmed(losses[other], losses[winner]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--books", type=Path, default=Path("../../Messungen/token-text/gutenberg-expanded"))
    parser.add_argument("--balance", type=Path, default=ROOT / "direct-balance-validation.tsv")
    parser.add_argument("--confirm", type=Path, help="directory with the development results")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--cuda-reuse", action="store_true",
                        help="128 threads per block, 16 per cell, reuse immutable graph indices")
    parser.add_argument("--export-dir", type=Path, help="new directory for the trained models and curves")
    args = parser.parse_args()
    graph = direct_balance.audit(args.balance) or direct_balance.BASE
    winner = audit(args.confirm, graph) if args.confirm else None
    if args.report:
        audit(args.report, graph, winner)
        return
    verify_files(args.books, bool(winner))
    subprocess.run(["cargo", "build", "--release", "--locked", "--example", "neural_signal",
                    "--features", "cuda,checkpoint"], check=True)
    directory = args.export_dir.resolve() if args.export_dir else Path(tempfile.mkdtemp(prefix="nerva-library-"))
    if args.export_dir:
        directory.mkdir()
    print(directory, flush=True)
    binary = directory / "neural_signal"
    shutil.copy("target/release/examples/neural_signal", binary)
    strategies, seeds, _, stage = plan(winner)
    refs, rows = [], []
    for arm in strategies:
        path = directory / f"{arm}-count.tsv"
        with path.open("x") as f:
            subprocess.run([binary, "--library", "--frequencies", arm, stage, args.books], stdout=f, check=True)
        refs.extend(read(path))
    write(directory / "frequencies.tsv", refs)
    execution = ["--cuda-reuse", "0", "128", "16"] if args.cuda_reuse else ["--cuda-batch", "0"]
    for seed, arm in product(seeds, strategies):
        path = directory / f"{arm}-{seed}.tsv"
        archive = path.with_suffix(".nvt")
        command = [binary, "--library", *execution, str(seed), *map(str, graph), arm,
                   stage, args.books, archive]
        rec = measure(command, path, archive)
        write(path.with_suffix(".meta"), rec)
        rows.extend(rec)
    write(directory / "results.tsv", rows)
    audit(directory, graph, winner)


if __name__ == "__main__":
    main()
