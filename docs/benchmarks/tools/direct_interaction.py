"""Audit all crossed contexts, retaining only true pairs for prediction quality."""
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

from direct_history import SEEDS, BOOKS, previous
import direct_library as lib
from direct_data import read
from direct_stories import measure, write

MODES = ("live", "off")
POSITIONS = (12, 17, 22)


def run(directory, books, models, jobs):
    lib.verify_files(books, False)
    expected = previous()
    subprocess.run(["cargo", "build", "--release", "--locked", "--example", "neural_signal",
                    "--features", "checkpoint"], check=True)
    binary = directory / "neural_signal"
    shutil.copy("target/release/examples/neural_signal", binary)

    def evaluate(key):
        seed, mode = key
        source, digest = "counts", "none"
        if seed:
            source = models / f"interleaved-{seed}.nvt"
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            if digest != expected[seed, 0, BOOKS[0]]["sha256"]:
                raise ValueError("the model differs from its original archive")
        out = directory / f"{seed}-{mode}.tsv"
        seconds, peak = measure(binary, ["--library", "--interaction", books, source, mode], out)
        print(seed, mode, f"{seconds:.2f} s", flush=True)
        return [dict(seed=seed, sha256=digest, elapsed_seconds=f"{seconds:.6f}", peak_rss_kib=peak, **r)
                for r in read(out)]

    with ThreadPoolExecutor(jobs) as pool:
        rows = list(pool.map(evaluate, [(0, "counts"), *((s, m) for m in MODES for s in SEEDS)]))
    write(directory / "results.tsv", [r for group in rows for r in group])


def summarize(rows):
    ref = previous()
    conditions = [(seed, 0, mode) for seed, mode in product(SEEDS, MODES)]
    conditions += [(0, i, "counts") for i in range(1, 5)]
    return check_projections(rows, ref, conditions)


def check_projections(rows, ref, conditions):
    """Match intervention rows to the exact frozen graphs and requested controls."""
    expected = {(s, o, m, b, t) for (s, o, m), b, t in product(conditions, BOOKS, POSITIONS)}
    data, resources = {}, {}
    for r in rows:
        seed, order, book, at = (int(r[k]) for k in ("seed", "order", "book", "at"))
        key = seed, order, r["mode"], book, at
        if key not in expected or key in data:
            raise ValueError(f"unmatched intervention {key}")
        baseline = ref[seed, order, book]
        costs = float(r["elapsed_seconds"]), int(r["peak_rss_kib"])
        if (int(r["scored"]) != 256 or r["sha256"] != baseline.get("sha256", "none")
                or resources.setdefault((seed, r["mode"]), costs) != costs
                or not all(0 < c < math.inf for c in costs)
                or not all(0 <= int(r[k]) <= 256 for k in ("hits", "additive_hits", "changed"))
                or not all(0 <= float(r[k]) < math.inf for k in ("nll", "additive_nll", "variation", "residual"))
                or not 0 <= float(r["max_error"]) < 1e-10 or not -1e-10 <= float(r["kl"]) < math.inf
                or float(r["residual"]) > 1e-10+float(r["variation"])):
            raise ValueError(f"inconsistent projection at {key}")
        if order in (1, 2) and (float(r["residual"]) >= 1e-18 or r["hits"] != r["additive_hits"]
                                or r["nll"] != r["additive_nll"] or int(r["changed"]) or float(r["kl"])):
            raise ValueError("an additive control acquired an interaction")
        data[key] = r
    if data.keys() != expected:
        raise ValueError("missing books, models or controls")
    print("seconds", sum(s for s, _ in resources.values()), "peak KiB", max(m for _, m in resources.values()))
    results, useful = [], []
    for seed, order, mode in conditions:
        records = [data[seed,order,mode,b,t] for b, t in product(BOOKS, POSITIONS)]
        loss, add, kl = (mean(float(r[f]) for r in records) for f in ("nll", "additive_nll", "kl"))
        total, residual = (math.fsum(float(r[f]) for r in records) for f in ("variation", "residual"))
        hits, ahits, flips = (sum(int(r[f]) for r in records) for f in ("hits", "additive_hits", "changed"))
        share = "NA" if total < 1e-18 else f"{residual/total:.10f}"
        results.append(dict(seed=seed, order=order, mode=mode, scored=2304, nll=f"{loss:.9f}",
                            additive_nll=f"{add:.9f}", extra=f"{add-loss:.9f}", hits=hits,
                            additive_hits=ahits, changed=flips, kl=f"{kl:.9f}", interaction_share=share))
        print(seed, order, mode, f"{loss:.6f}", f"gap {add-loss:.6f}", "hits", hits, ahits,
              "flips", flips, "share", share)
        if mode == "live":
            useful.append(add-loss >= .02)
    print("gain >=0.02 in all starts", all(useful))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--books", type=Path, default=Path("../../Messungen/token-text/gutenberg-expanded"))
    parser.add_argument("--jobs", type=int, default=2)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--report", type=Path)
    group.add_argument("--models", type=Path)
    args = parser.parse_args()
    if args.report:
        summary = summarize(read(args.report / "results.tsv"))
        if read(args.report / "summary.tsv") != [{k: str(v) for k, v in r.items()} for r in summary]:
            raise ValueError("inconsistent interaction summary")
        return
    directory = Path(tempfile.mkdtemp(prefix="nerva-interaction-"))
    print(directory, flush=True)
    run(directory, args.books, args.models, args.jobs)
    write(directory / "summary.tsv", summarize(read(directory / "results.tsv")))


if __name__ == "__main__":
    main()
