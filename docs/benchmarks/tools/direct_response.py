"""Measure region saturation and token counterfactuals under projection ablation."""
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
from direct_signal import BOOKS
from direct_stories import measure, write

SEEDS = range(14601, 14604)
ARMS = {"intact": 0, "no-feedback": 2160, "no-lateral": 3040, "both": 5200}
SHAPES = tuple(product((526, 1000, 1730), (1, 2)))
POSITIONS = (1, 4, 8, 10, 11, 12, 13, 16, 22)


def report(rows):
    index = {}
    for r in rows:
        n, k, seed, t = map(int, (r["cells"], r["k"], r["seed"], r["position"]))
        arm, region = r["arm"], r["region"]
        key = (n, k), seed, arm, t, region
        if (key in index or int(r["disabled"]) != ARMS[arm]*k
                or int(r["observations"]) != 16*(135 if region == "output" else n-270)
                or not 0 <= float(r["saturation"]) <= 1 or not 0 <= float(r["mean_abs"]) <= 1
                or (t < 11 and float(r["change_rms"]) != 0)
                or (region == "output" and not math.isfinite(float(r["centered_logit_rms"])))):
            raise ValueError(f"invalid probe {key}")
        index[key] = r
    if set(index) != set(product(SHAPES, SEEDS, ARMS, POSITIONS, ("output", "core"))):
        raise ValueError("unmatched response probes")
    for shape in SHAPES:
        def avg(a, field, t=11):
            return mean(float(index[shape, s, a, t, "output"][field]) for s in SEEDS)
        sat = [avg(a, "saturation") for a in ARMS]
        rms = [avg(a, "centered_logit_rms") for a in ARMS]
        print(shape, "saturation", *[f"{x:.4f}" for x in sat], "change", *[f"{x:.6g}" for x in rms],
              "criterion", sat[0] > .5 and max(rms[1:3]) > 0 and max(rms[1:3]) >= 2*rms[0])
    print("seconds", sum(float(r["seconds"]) for r in rows[::18]), "peak KiB", max(int(r["peak_kib"]) for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--books", type=Path, default=Path("../../Messungen/token-text/gutenberg-prose"))
    parser.add_argument("--report", type=Path)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    if args.report:
        report(read(args.report))
        return
    for book, digest in BOOKS.items():
        if hashlib.sha256((args.books / f"pg{book}.raw").read_bytes()).hexdigest() != digest:
            parser.error(f"unexpected contents for pg{book}")
    subprocess.run(["cargo", "build", "--release", "--example", "neural_signal", "--locked"], check=True)
    directory = Path(tempfile.mkdtemp(prefix="nerva-response-"))
    print(directory, flush=True)
    binary = directory / "run"
    shutil.copy("target/release/examples/neural_signal", binary)

    def trial(job):
        seed, (n, k), arm = job
        path = directory / f"{seed}-{n}-{k}-{arm}.tsv"
        command = ["--response", str(seed), str(n), str(k), arm, args.books]
        seconds, rss = measure(binary, command, path)
        return [dict(**row, seconds=f"{seconds:.6f}", peak_kib=rss) for row in read(path)]

    with ThreadPoolExecutor(args.jobs) as pool:
        rows = [r for result in pool.map(trial, product(SEEDS, SHAPES, ARMS)) for r in result]
    write(directory / "results.tsv", rows)
    report(rows)


if __name__ == "__main__":
    main()
