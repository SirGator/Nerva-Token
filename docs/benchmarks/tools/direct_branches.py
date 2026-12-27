"""Check every neural logit against full replay, and time the single-point diagnostic."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import argparse
import hashlib
import math
import shutil
import subprocess
import tempfile

import direct_interaction as crossed
import direct_library as lib
from direct_data import read
from direct_stories import measure, write

TAGS = ("seed", "sha256", "elapsed_seconds", "peak_rss_kib")
FLAGS = ("--interaction-check", "--interaction")
REFERENCE = lib.ROOT / "direct-interaction/results.tsv"


def groups():
    keys = list(product(crossed.SEEDS, crossed.MODES))
    rows = read(REFERENCE)
    crossed.summarize(rows)
    return {(seed, mode): [r for r in rows if r["seed"] == str(seed) and r["mode"] == mode]
            for seed, mode in keys}


def output(rows):
    return [{k: v for k, v in r.items() if k not in TAGS} for r in rows]


def audit(path):
    ref = groups()
    results = read(path)
    expected = {(seed, mode, f) for (seed, mode), f in product(ref, FLAGS)}
    elapsed, old, peak = {f: 0. for f in FLAGS}, 0, 0
    for row in results:
        seed, mode, flag = int(row["seed"]), row["mode"], row["flag"]
        if (seed, mode, flag) not in expected:
            raise ValueError("unmatched logit check")
        expected.remove((seed, mode, flag))
        source = ref[seed, mode][0]
        if (row["sha256"] != source["sha256"] or int(row["outputs"]) != 18432*135
                or not 0 < float(row["elapsed_seconds"]) < math.inf or int(row["peak_rss_kib"]) <= 0):
            raise ValueError("bad process metadata")
        elapsed[flag] += float(row["elapsed_seconds"])
        if flag == FLAGS[1]:
            old += float(source["elapsed_seconds"])
        peak = max(peak, int(row["peak_rss_kib"]))
    if expected:
        raise ValueError("missing runs")
    print("verified logit comparisons", len(ref)*18432*135)
    print("prior full sum", old, "check and branched sums", elapsed, "peak KiB", peak)


def run(directory, books, models, jobs):
    ref = groups()
    lib.verify_files(books, False)
    subprocess.run(["cargo", "build", "--release", "--locked", "--example", "neural_signal",
                    "--features", "checkpoint"], check=True)
    binary = directory / "neural_signal"
    shutil.copy("target/release/examples/neural_signal", binary)

    def verify(key):
        seed, mode = key
        model = models / f"interleaved-{seed}.nvt"
        digest = hashlib.sha256(model.read_bytes()).hexdigest()
        if digest != ref[key][0]["sha256"]:
            raise ValueError("changed archive")
        records = []
        for flag in FLAGS:
            out = directory / f"{seed}-{mode}{flag}.tsv"
            seconds, peak = measure(binary, ["--library", flag, books, model, mode], out)
            if read(out) != output(ref[key]):
                raise ValueError("archive diagnostics changed")
            records.append(dict(seed=seed, mode=mode, sha256=digest, flag=flag, outputs=18432*135,
                                elapsed_seconds=f"{seconds:.6f}", peak_rss_kib=peak))
            print(seed, mode, flag, f"{seconds:.2f}", flush=True)
        return records

    with ThreadPoolExecutor(jobs) as pool:
        write(directory / "resources.tsv", [r for records in pool.map(verify, ref) for r in records])
    audit(directory / "resources.tsv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--books", type=Path, default=Path("../../Messungen/token-text/gutenberg-expanded"))
    parser.add_argument("--jobs", type=int, default=3)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--models", type=Path)
    group.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.report:
        return audit(args.report)
    directory = Path(tempfile.mkdtemp(prefix="nerva-branches-"))
    print(directory, flush=True)
    run(directory, args.books, args.models, args.jobs)


if __name__ == "__main__":
    main()
