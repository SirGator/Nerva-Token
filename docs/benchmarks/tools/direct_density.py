"""Cross core width with contact budget at equal direct training volume."""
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

from direct_data import read
from direct_duration import STEPS
from direct_signal import BOOKS, measure
from direct_stories import write

ARMS = list(product((526, 1000, 1730), (1, 2)))
BASE = (1000, 1)


def audit(path, winner=None, frequencies=None):
    test = winner is not None
    arms = ARMS if not test else list(dict.fromkeys([BASE, winner]))
    seeds = range(14604, 14607) if test else range(14601, 14604)
    runs = {key: [] for key in product(seeds, arms)}
    for row in read(path):
        n = int(row["neurons"])
        k, rem = divmod(int(row["edges"]), 16000)
        key = int(row["seed"]), (n, k)
        step = int(row["updates"])
        size = 5632 if row["stage"] == "validation" else 11264
        phase = "Development" if step <= 1024 else "Consolidation" if step <= 2048 else "FineTuning"
        if (key not in runs or rem or row["phase"] != phase
                or int(row["scored"]) != size or int(row["train_targets"]) != step * 88
                or not math.isclose(float(row["gain"]), 3000 * k / n, rel_tol=1e-6)
                or (row["data"], row["bias"], row["temperature"], row["lr"], row["backend"])
                != ("books", "cell", "0.02", "0.008", "cuda")
                or not 0 <= float(row["nll"]) < math.inf or not 0 <= int(row["hits"]) <= size
                or not 0 < int(row["reached_pairs"]) <= 135**2
                or int(row["two_step_paths"]) < int(row["reached_pairs"])):
            raise ValueError(f"unmatched measurement at {key}, {step}")
        runs[key].append(row)
    sequence = [("validation", step) for step in STEPS]
    if test:
        sequence.extend([("test", 4096), ("no-write", 4096)])
    losses = {}
    for key, group in runs.items():
        if [(r["stage"], int(r["updates"])) for r in group] != sequence:
            raise ValueError(f"missing measurement for {key}")
        for field in ("two_step_paths", "reached_pairs", "max_incoming"):
            if len({r[field] for r in group}) != 1:
                raise ValueError("the measured topology must remain fixed")
    for arm in arms:
        results = [runs[(seed, arm)] for seed in seeds]
        curve = [mean(float(r["nll"]) for r in rows) for rows in zip(*results)]
        idx = -2 if test else -1
        losses[arm] = curve[idx]
        print(arm, "nll", *[f"{x:.5f}" for x in curve], "hits", sum(int(r[idx]["hits"]) for r in results),
              "coverage", mean(int(r[0]["reached_pairs"]) for r in results) / 135**2,
              "paths", mean(int(r[0]["two_step_paths"]) for r in results),
              "train sec", sum(float(r[-1]["train_seconds"]) for r in results))
        if test:
            print("test losses", *[r[idx]["nll"] for r in results])
    print("seconds", sum(float(group[-1]["elapsed_seconds"]) for group in runs.values()),
          "peak KiB", max(int(group[-1]["peak_rss_kib"]) for group in runs.values()))
    if not test:
        selected = min(arms, key=lambda a: (losses[a], a[1], a[0]))
        print("selected", selected)
        return selected
    if frequencies is not None:
        refs = read(frequencies)
        if ([r["arm"] for r in refs] != ["unigram", "bigram"]
                or any(r["data"] != "books" or int(r["train_targets"]) != 45056
                       or int(r["scored"]) != 11264 or not 0 <= float(r["nll"]) < math.inf
                       for r in refs)):
            raise ValueError("unmatched frequency controls")
        references = {
            "initial graph": [float(runs[s, BASE][-2]["nll"]) for s in seeds],
            "bigram": [float(refs[1]["nll"])] * len(seeds),
        }
        candidate = [float(runs[s, winner][-2]["nll"]) for s in seeds]
        for name, reference in references.items():
            gains = [a-b for a, b in zip(reference, candidate)]
            print("against", name, "improvement", mean(gains), "confirmed",
                  min(gains) > 0 and mean(gains) >= .02)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--books", type=Path, default=Path("../../Messungen/token-text/gutenberg-prose"))
    parser.add_argument("--report", type=Path)
    parser.add_argument("--confirm", type=Path, help="use this validation archive to select and test")
    parser.add_argument("--frequencies", type=Path, help="matched baselines for a confirmation report")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--export-dir", type=Path, help="new directory for selected graphs")
    args = parser.parse_args()
    winner = audit(args.confirm) if args.confirm else None
    if args.report:
        audit(args.report, winner, args.frequencies)
        return
    for book, digest in BOOKS.items():
        if hashlib.sha256((args.books / f"pg{book}.raw").read_bytes()).hexdigest() != digest:
            parser.error(f"unexpected contents for pg{book}")
    subprocess.run(["cargo", "build", "--release", "--locked", "--example", "neural_signal",
                    "--features", "cuda,checkpoint"], check=True)
    directory = Path(tempfile.mkdtemp(prefix="nerva-density-"))
    print(directory, flush=True)
    binary = directory / "run"
    shutil.copy("target/release/examples/neural_signal", binary)
    if args.export_dir:
        args.export_dir.mkdir()
    arms = list(dict.fromkeys([BASE, winner])) if winner else ARMS
    seeds = range(14604, 14607) if winner else range(14601, 14604)

    def trial(job):
        s, (n, k) = job
        path = directory / f"density-{s}-{n}-{k}.tsv"
        command = [binary, "books", str(s), str(3000*k/n), "0.02", "0.008", "cell",
                   "density-test" if winner else "validation", "--cuda-batch", "0", "--density",
                   str(n), str(k), "--rows", "2048", "--duration", "1024", "4096"]
        if args.export_dir:
            command.extend(["--book-archive", args.export_dir / f"{path.stem}.nvt"])
        return measure(command + [args.books], path, dict(backend="cuda"))

    with ThreadPoolExecutor(args.jobs) as pool:
        rows = [r for result in pool.map(trial, product(seeds, arms)) for r in result]
    output = directory / "results.tsv"
    write(output, rows)
    if winner:
        with (directory / "frequencies.tsv").open("x") as dest:
            subprocess.run([binary, "--density-frequencies", args.books], stdout=dest, check=True)
    audit(output, winner, directory / "frequencies.tsv" if winner else None)


if __name__ == "__main__":
    main()
