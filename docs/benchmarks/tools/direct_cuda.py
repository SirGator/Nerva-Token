"""Alternate CPU and resident CUDA on the same initial graphs and text."""
import argparse
import csv
import hashlib
from pathlib import Path
import shutil
import statistics
import subprocess
import tempfile

from direct_data import audit, read
from direct_signal import BOOKS, measure


def jobs():
    for s in range(14401, 14404):
        for corpus, g, t, n in [("stories", "2", "0.08", "1024"), ("books", "3", "0.02", "2048")]:
            order = ("cuda", "cpu") if (s % 2 == 1) == (corpus == "stories") else ("cpu", "cuda")
            for backend in order:
                yield (corpus, str(s), g, t, "0.008", "cell", "validation", "broad", n, backend)


def report(directory):
    trials = directory / "direct-cuda.tsv"
    free = directory / "direct-cuda-free.tsv"
    final = audit(trials, free, jobs(), "validation")
    records, samples = read(trials), read(free)
    for corpus in ("books", "stories"):
        deltas = []
        speed = []
        pairs = 0
        for seed in range(14401, 14404):
            runs = [r for r in final if (r["data"], r["seed"]) == (corpus, str(seed))]
            cpu, gpu = sorted(runs, key=lambda r: r["backend"])
            starts = [r["nll"] for r in records if r["updates"] == "0" and r["data"] == corpus
                      and r["seed"] == str(seed)]
            if len(set(starts)) != 1:
                raise ValueError("unmatched initial loss")
            change = float(gpu["nll"]) - float(cpu["nll"])
            deltas.append(change)
            speed.append(float(cpu["train_seconds"]) / float(gpu["train_seconds"]))
            pairs += gpu.get("valid_pairs", 0) - cpu.get("valid_pairs", 0)
            print(corpus, seed, "cpu", cpu["nll"], "cuda", gpu["nll"], "delta", f"{change:.6f}",
                  "speed", f"{speed[-1]:.3f}", "pairs", cpu.get("valid_pairs"), gpu.get("valid_pairs"))
        for backend in ("cpu", "cuda"):
            group = [r for r in final if r["data"] == corpus and r["backend"] == backend]
            print(backend, "mean loss", statistics.mean(float(r["nll"]) for r in group),
                  "hits", sum(int(r["hits"]) for r in group),
                  "train sec", sum(float(r["train_seconds"]) for r in group),
                  "total sec", sum(float(r["elapsed_seconds"]) for r in group),
                  "peak RSS", max(int(r["peak_rss_kib"]) for r in group))
        print("mean delta", statistics.mean(deltas), "median speed", statistics.median(speed),
              "criterion", abs(statistics.mean(deltas)) <= 0.01 and pairs >= -3)
    continuations = {}
    for r in samples:
        key = r["seed"], r["row"]
        continuations.setdefault(key, set()).add(r["continuation"])
    print("changed greedy sequences", sum(len(group) > 1 for group in continuations.values()),
          "of", len(continuations))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--books", type=Path, default=Path("../../Messungen/token-text/gutenberg-prose"))
    parser.add_argument("--report", type=Path)
    opt = parser.parse_args()
    if opt.report:
        report(opt.report)
        return
    for book, digest in BOOKS.items():
        if hashlib.sha256((opt.books / f"pg{book}.raw").read_bytes()).hexdigest() != digest:
            parser.error(f"unexpected contents for pg{book}")
    subprocess.run(["cargo", "build", "--release", "--locked", "--example", "neural_signal",
                    "--features", "cuda,checkpoint"], check=True)
    directory = Path(tempfile.mkdtemp(prefix="nerva-cuda-"))
    print(directory, flush=True)
    binary = directory / "run"
    shutil.copy("target/release/examples/neural_signal", binary)
    rows = []
    for cfg in jobs():
        path = directory / ("-".join(cfg) + ".tsv")
        command = [binary, *cfg[:7]]
        if cfg[-1] == "cuda":
            command.extend(["--cuda-batch", "0"])
        command.extend(["--regions", cfg[7], path.with_suffix(".free"), "--rows", cfg[8]])
        if cfg[0] == "books":
            command.append(opt.books)
        rows.extend(measure(command, path, dict(layout=cfg[7], train_rows=cfg[8], backend=cfg[-1])))
    with (directory / "direct-cuda.tsv").open("x") as dest:
        writer = csv.DictWriter(dest, rows[0], delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (directory / "direct-cuda-free.tsv").open("x") as dest:
        for i, path in enumerate(sorted(directory.glob("*.free"))):
            with path.open() as handle:
                header = next(handle)
                if i == 0:
                    dest.write("run\t" + header)
                for line in handle:
                    dest.write(path.stem + "\t" + line)
    report(directory)


if __name__ == "__main__":
    main()
