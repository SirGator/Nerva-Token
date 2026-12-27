"""Measure the sensitivity and usefulness of earlier input with a fixed suffix."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from itertools import product
import math
from pathlib import Path
import shutil
from statistics import mean
import subprocess
import tempfile

import direct_library as lib
from direct_data import read
from direct_stories import measure, write

ROOT = lib.ROOT
SEEDS = (14804, 14805, 14806)
BOOKS = lib.VALID
HISTORIES = ("all", "full", *(str(i) for i in range(12)))


def previous():
    scores = {}
    for r in read(ROOT / "direct-library-test/results.tsv"):
        if r["strategy"] == "interleaved" and r["stage"] == "validation" and r["updates"] == "4096":
            scores[int(r["seed"]), 0, int(r["book"])] = r
    for r in read(ROOT / "direct-library-validation/frequencies.tsv"):
        if r["strategy"] == "interleaved":
            scores[0, int(r["order"]), int(r["book"])] = r
    return scores


def run(directory, books, models, jobs):
    lib.verify_files(books, False)
    expected = previous()
    subprocess.run(["cargo", "build", "--release", "--locked", "--example", "neural_signal",
                    "--features", "checkpoint"], check=True)
    binary = directory / "neural_signal"
    shutil.copy("target/release/examples/neural_signal", binary)

    def evaluate(seed):
        source, digest = "counts", "none"
        if seed:
            source = models / f"interleaved-{seed}.nvt"
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            if digest != expected[seed, 0, BOOKS[0]]["sha256"]:
                raise ValueError("the model differs from its original archive")
        out = directory / f"{seed}.tsv"
        seconds, peak = measure(binary, ["--library", "--history", books, source], out)
        print(seed, f"{seconds:.2f} s", flush=True)
        return [dict(seed=seed, sha256=digest, elapsed_seconds=f"{seconds:.6f}", peak_rss_kib=peak, **r)
                for r in read(out)]

    with ThreadPoolExecutor(jobs) as pool:
        rows = list(pool.map(evaluate, (0, *SEEDS)))
    write(directory / "results.tsv", [r for group in rows for r in group])


def summarize(rows):
    ref = previous()
    expected = {(seed, order, book, h) for seed, order, book in ref for h in HISTORIES}
    records, resources = {}, {}
    for r in rows:
        seed, order, book = (int(r[k]) for k in ("seed", "order", "book"))
        h = r["history"]
        key = seed, order, book, h
        if key not in expected or key in records:
            raise ValueError(f"unmatched probe {key}")
        original = ref[seed, order, book]
        n, hits, changes = map(int, (r["scored"], r["hits"], r["changed"]))
        loss, kl = float(r["nll"]), float(r["kl"])
        costs = float(r["elapsed_seconds"]), int(r["peak_rss_kib"])
        if (n != (5632 if h == "all" else 2816) or r["sha256"] != original.get("sha256", "none")
                or not (0 <= hits <= n and 0 <= changes <= n and 0 <= loss < math.inf and 0 <= kl < math.inf)
                or resources.setdefault(seed, costs) != costs or not all(0 < c < math.inf for c in costs)):
            raise ValueError(f"unexpected probe metrics at {key}")
        if h == "all" and (abs(loss-float(original["nll"])) > 1e-5 or hits != int(original["hits"])):
            raise ValueError(f"unaltered reference not reproduced {key}")
        if h in ("full", "all") and (changes or kl):
            raise ValueError("the control must not change its own prediction")
        records[key] = loss, hits, changes, kl
    if set(records) != expected:
        raise ValueError("incomplete coverage")
    print("seconds", sum(s for s, _ in resources.values()), "peak KiB", max(m for _, m in resources.values()))
    results, useful = [], []
    for seed, order in [*product(SEEDS, (0,)), *product((0,), range(1, 5))]:
        values = {}
        for h in HISTORIES[1:]:
            points = [records[seed, order, book, h] for book in BOOKS]
            if order and h != "full" and int(h) >= order - 1:
                if points != [records[seed, order, book, "full"] for book in BOOKS]:
                    raise ValueError("counts use information outside their history")
            loss, hits, changes, kl = zip(*points)
            values[h] = mean(loss), sum(hits), sum(changes), mean(kl)
        baseline = values["full"][0]
        for h, (loss, hits, changed, kl) in values.items():
            results.append(dict(seed=seed, order=order, history=h, nll=f"{loss:.9f}",
                                extra=f"{loss-baseline:.9f}", scored=8448, hits=hits,
                                changed=changed, kl=f"{kl:.9f}"))
        residuals = [values[str(k)][0]-baseline for k in range(12)]
        length = next((k for k in range(12) if max(abs(x) for x in residuals[k:]) <= .01), None)
        print(seed, order, "full", f"{baseline:.5f}", "residuals",
              [round(x, 5) for x in residuals], "within 0.01", length)
        if seed:
            useful.append(residuals[3] >= .02)
    print("useful beyond 3 under the protocol", all(useful))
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
            raise ValueError("inconsistent summary")
        return
    directory = Path(tempfile.mkdtemp(prefix="nerva-history-"))
    print(directory, flush=True)
    run(directory, args.books, args.models, args.jobs)
    write(directory / "summary.tsv", summarize(read(directory / "results.tsv")))


if __name__ == "__main__":
    main()
