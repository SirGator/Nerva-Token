"""Measure whether changed initial weights restore a direct response to input."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean
import hashlib
import math
import shutil
import subprocess
import tempfile

from direct_data import read
from direct_duration import STEPS
from direct_signal import BOOKS, measure
from direct_stories import write

SEEDS = range(14611, 14614)
TEST_SEEDS = range(14614, 14617)
DENSITY = (1730, 2, "raw")
SCALES = ("raw", "uniform", "target", "loop")
GRAPHS = [(526, 1), (1000, 2), (526, 2)]
BASE = (1000, 1, "raw")
ARMS = [(*g, s) for g, s in product(GRAPHS, SCALES)] + [BASE]
PROBES = ("output_samples", "output_abs", "saturation", "change_rms", "centered_logit_rms")


def audit(path, winner=None, frequencies=None):
    test = winner is not None
    seeds = TEST_SEEDS if test else SEEDS
    arms = [BASE, DENSITY, winner] if test else ARMS
    runs = {key: [] for key in product(seeds, arms)}
    topologies = {}
    for row in read(path):
        n = int(row["neurons"])
        k, rem = divmod(int(row["edges"]), 16000)
        seed = int(row["seed"])
        key = seed, (n, k, row["scaling"])
        step = int(row["updates"])
        phase = "Development" if step <= 1024 else "Consolidation" if step <= 2048 else "FineTuning"
        valid = row["stage"] == "validation"
        size = 5632 if valid else 11264
        if (key not in runs or rem or row["phase"] != phase
                or int(row["scored"]) != size or int(row["train_targets"]) != step * 88
                or not math.isclose(float(row["gain"]), 3000 * k / n, rel_tol=1e-6)
                or (row["data"], row["bias"], row["temperature"], row["lr"], row["backend"])
                != ("books", "cell", "0.02", "0.008", "cpu")
                or not math.isfinite(float(row["nll"])) or not 0 <= int(row["hits"]) <= size):
            raise ValueError(f"unmatched measurement at {key}, {step}")
        topology = tuple(int(row[x]) for x in ("two_step_paths", "reached_pairs", "max_incoming"))
        if (topologies.setdefault((seed, n, k), topology) != topology
                or not 0 < topology[1] <= min(topology[0], 135 ** 2) or topology[2] <= 0):
            raise ValueError(f"changed graph at {key}, {step}")
        if valid and step in (0, 1024, 4096):
            if (int(row["output_samples"]) != 2160
                    or any(not 0 <= float(row[c]) < math.inf for c in PROBES[1:])
                    or float(row["saturation"]) > 1 or float(row["output_abs"]) > 1):
                raise ValueError(f"invalid probe at {key}, {step}")
        elif any(row[c] != "NA" for c in PROBES):
            raise ValueError(f"unexpected probe at {key}, {step}")
        runs[key].append(row)
    stages = [("validation", step) for step in STEPS]
    if test:
        stages.extend([("test", 4096), ("no-write", 4096)])
    for key, group in runs.items():
        if [(r["stage"], int(r["updates"])) for r in group] != stages:
            raise ValueError(f"incomplete training curve for {key}")
    if test:
        return confirmation(runs, winner, frequencies)
    # r = 1/k here, so all four factors equal 1/2 for both starts.
    for seed in SEEDS:
        uniform, target = (runs[(seed, (1000, 2, arm))] for arm in ("uniform", "target"))
        if any(a[f] != b[f] for a, b in zip(uniform, target)
               for f in ("nll", "hits", "types", "mode_count", "memory", *PROBES)):
            raise ValueError(f"identical initial weights gave different results at {seed}")
    losses, sat = {}, {}
    for arm in ARMS:
        curves = [runs[(seed, arm)] for seed in SEEDS]
        scores = [mean(float(r["nll"]) for r in rows) for rows in zip(*curves)]
        trials = [g[-1] for g in curves]
        print(arm, "nll", *[f"{x:.5f}" for x in scores], "hits", sum(int(r["hits"]) for r in trials))
        losses[arm] = scores[-1]
        for field in ("saturation", "centered_logit_rms"):
            vals = [mean(float(g[t][field]) for g in curves) for t in (0, 3, 7)]
            if field == "saturation":
                sat[arm] = vals[0]
            print(field, *[f"{x:.6g}" for x in vals])
    print("seconds", sum(float(g[-1]["elapsed_seconds"]) for g in runs.values()),
          "peak KiB", max(int(g[-1]["peak_rss_kib"]) for g in runs.values()))
    return select(losses, sat)


def select(losses, sat):
    corrected = [a for a in ARMS if a[2] != "raw" and sat[a] < .1
                 and losses[(*a[:2], "raw")] - losses[a] >= .1]
    if corrected:
        best = min(corrected, key=lambda a: (losses[a], a[1], a[0], SCALES.index(a[2])))
        improvement = losses[BASE] - losses[best]
        print("corrected", corrected, "best", best, "improvement vs reference", improvement)
        if improvement >= .02:
            return best
    print("No confirmation under the declared criteria.")
    return None


def confirmed(reference, candidate):
    if len(reference) != len(TEST_SEEDS) or len(candidate) != len(TEST_SEEDS):
        raise ValueError("unmatched confirmation seeds")
    gaps = [a-b for a, b in zip(reference, candidate)]
    return all(gap > 0 for gap in gaps) and mean(gaps) >= 0.02


def confirmation(runs, winner, frequencies):
    refs = read(frequencies)
    if ([r["arm"] for r in refs] != ["unigram", "bigram"]
            or any(r["data"] != "books" or int(r["scored"]) != 11264
                   or int(r["train_targets"]) != 45056 or not math.isfinite(float(r["nll"])) for r in refs)):
        raise ValueError("missing matched frequency reference")
    losses = {"bigram": [float(refs[1]["nll"])] * len(TEST_SEEDS)}
    for arm in [BASE, DENSITY, winner]:
        group = [runs[s, arm] for s in TEST_SEEDS]
        scores = [float(g[-2]["nll"]) for g in group]
        losses[arm] = scores
        print(arm, "nll", *scores, "mean", mean(scores),
              "hits", sum(int(g[-2]["hits"]) for g in group),
              "no-write", mean(float(g[-1]["nll"]) for g in group),
              "train sec", sum(float(g[-1]["train_seconds"]) for g in group),
              "elapsed sec", sum(float(g[-1]["elapsed_seconds"]) for g in group),
              "peak KiB", max(int(g[-1]["peak_rss_kib"]) for g in group))
    for other in (BASE, DENSITY, "bigram"):
        print("against", other, "improvement", mean(losses[other])-mean(losses[winner]),
              "confirmed", confirmed(losses[other], losses[winner]))
    return losses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--books", type=Path, default=Path("../../Messungen/token-text/gutenberg-prose"))
    parser.add_argument("--report", type=Path)
    parser.add_argument("--confirm", type=Path, help="select from this validation archive")
    parser.add_argument("--frequencies", type=Path, help="matched frequency file with --confirm and --report")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--export-dir", type=Path, help="new directory for all inference graphs")
    args = parser.parse_args()
    winner = audit(args.confirm) if args.confirm else None
    if args.confirm and winner is None:
        parser.error("validation does not meet the threshold for confirmation")
    if args.report:
        if winner and not args.frequencies:
            parser.error("--confirm --report requires --frequencies")
        audit(args.report, winner, args.frequencies)
        return
    for book, digest in BOOKS.items():
        if hashlib.sha256((args.books / f"pg{book}.raw").read_bytes()).hexdigest() != digest:
            parser.error(f"unexpected contents for pg{book}")
    subprocess.run(["cargo", "build", "--release", "--locked", "--example", "neural_signal",
                    "--features", "checkpoint"], check=True)
    directory = Path(tempfile.mkdtemp(prefix="nerva-balance-"))
    print(directory, flush=True)
    binary = directory / "run"
    shutil.copy("target/release/examples/neural_signal", binary)
    if args.export_dir:
        args.export_dir.mkdir()

    def trial(job):
        s, (n, k, mode) = job
        path = directory / f"balance-{s}-{n}-{k}-{mode}.tsv"
        command = [binary, "books", str(s), str(3000*k/n), "0.02", "0.008", "cell",
                   "balance-test" if winner else "validation", "--density", str(n), str(k), "--scale", mode,
                   "--rows", "2048", "--duration", "1024", "4096"]
        if args.export_dir:
            command.extend(["--book-archive", args.export_dir / f"{path.stem}.nvt"])
        return measure(command + [args.books], path, dict(backend="cpu", scaling=mode))

    grid = product(TEST_SEEDS, [BASE, DENSITY, winner]) if winner else product(SEEDS, ARMS)
    with ThreadPoolExecutor(args.jobs) as pool:
        rows = [r for result in pool.map(trial, grid) for r in result]
    output = directory / "results.tsv"
    write(output, rows)
    frequencies = directory / "frequencies.tsv"
    if winner:
        with frequencies.open("x") as dest:
            subprocess.run([binary, "--balance-frequencies", args.books], stdout=dest, check=True)
    audit(output, winner, frequencies)


if __name__ == "__main__":
    main()
