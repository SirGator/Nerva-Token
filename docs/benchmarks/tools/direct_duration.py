"""Reproduce the fixed-text phase and learning-rate comparison."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean
import csv
import hashlib
import math
import shutil
import subprocess
import tempfile

from direct_data import read
from direct_signal import BOOKS, measure

STEPS = (0, 256, 512, 1024, 1536, 2048, 3072, 4096)
RATES = ("0.004", "0.008", "0.012", "0.016")
BASE = ("0.008", 256, 1024)


def search():
    return [(s, lr, phase, 4096) for s, lr, phase in product(
        range(14301, 14304), RATES, (256, 1024))]


def confirm(winner):
    return [(s, *arm) for s in range(14304, 14307) for arm in dict.fromkeys((BASE, winner))]


def audit(path, configs, test):
    runs = defaultdict(list)
    initial = {}
    for r in read(path):
        seed, phase, stop, update = (int(r[k]) for k in ("seed", "development", "stop", "updates"))
        key = (seed, r["lr"], phase, stop)
        runs[key].append(r)
        if update == 0:
            if initial.setdefault(seed, r["nll"]) != r["nll"]:
                raise ValueError("unmatched initial loss")
        expected = ("Development" if update <= phase else
                    "Consolidation" if update <= 2 * phase else "FineTuning")
        if (r["phase"] != expected or int(r["train_targets"]) != update * 88
                or int(r["scored"]) != (256 if r["stage"] == "validation" else 512) * 22
                or not math.isfinite(float(r["nll"])) or int(r["hits"]) > int(r["scored"])
                or (r["gain"], r["temperature"], r["bias"], r["data"]) != ("3", "0.02", "cell", "books")):
            raise ValueError(f"invalid row for {key} at {update}")
    if set(runs) != set(configs):
        raise ValueError("incomplete or unexpected runs")
    for (_, _, _, stop), run in runs.items():
        sequence = [("validation", n) for n in STEPS if n <= stop]
        if test:
            sequence += [("test", stop), ("no-write", stop)]
        if [(r["stage"], int(r["updates"])) for r in run] != sequence:
            raise ValueError("missing or repeated measurements")
    return runs


def select(runs):
    candidates = defaultdict(list)
    for (_, lr, phase, _), run in runs.items():
        for r in run:
            n = int(r["updates"])
            if r["stage"] == "validation" and n >= 1024 and r["phase"] == "FineTuning":
                candidates[lr, phase, n].append(float(r["nll"]))
    if not candidates or any(len(values) != 3 for values in candidates.values()):
        raise ValueError("need three validation seeds for each candidate")
    return min(candidates, key=lambda a: (mean(candidates[a]), a[2], float(a[0]), a[1]))


def report(path, test, configs):
    runs = audit(path, configs, test)
    for arm in dict.fromkeys(k[1:] for k in configs):
        group = [run for k, run in runs.items() if k[1:] == arm]
        print(arm, *[f"{mean(float(r['nll']) for r in rows):.6f}" for rows in zip(*group)])
        if test:
            print("test losses", *[row[-2]["nll"] for row in group], "hits",
                  sum(int(row[-2]["hits"]) for row in group), "targets", arm[-1] * 88)
    print("seconds", sum(float(run[-1]["elapsed_seconds"]) for run in runs.values()),
          "peak KiB", max(int(run[-1]["peak_rss_kib"]) for run in runs.values()))
    if not test:
        print("selected", select(runs))


def trial(binary, books, test, config, export_dir):
    seed, lr, phase, total = config
    path = binary.parent / ("-".join(map(str, config)) + ".tsv")
    command = [binary, "books", str(seed), "3", "0.02", lr, "cell",
               "duration-test" if test else "validation", "--layout", "broad",
               "--rows", "2048", "--duration", str(phase), str(total), books]
    if export_dir:
        command[-1:-1] = ["--book-archive", export_dir / f"prose-{path.stem}.nvt"]
    return measure(command, path, dict(development=phase, stop=total))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--books", type=Path, default=Path("../../Messungen/token-text/gutenberg-prose"))
    parser.add_argument("--confirm", type=Path, help="select on this validation archive and score new passages")
    parser.add_argument("--report", type=Path, help="audit existing results without retraining")
    parser.add_argument("--export-dir", type=Path, help="save frozen direct models with training-only BPE in a new directory")
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--archive", type=Path, help="require reproduction except timing and memory")
    args = parser.parse_args()
    test = args.confirm is not None
    configs = confirm(select(audit(args.confirm, search(), False))) if test else search()
    if args.report:
        report(args.report, test, configs)
        return
    for book, digest in BOOKS.items():
        if hashlib.sha256((args.books / f"pg{book}.raw").read_bytes()).hexdigest() != digest:
            parser.error(f"unexpected contents for pg{book}")
    flags = ["--features", "checkpoint"] if args.export_dir else []
    subprocess.run(["cargo", "build", "--release", "--locked", "--example", "neural_signal", *flags], check=True)
    if args.export_dir:
        args.export_dir.mkdir()
    directory = Path(tempfile.mkdtemp(prefix="nerva-duration-"))
    print(directory, flush=True)
    binary = directory / "run"
    shutil.copy("target/release/examples/neural_signal", binary)
    with ThreadPoolExecutor(args.jobs) as pool:
        groups = pool.map(lambda k: trial(binary, args.books, test, k, args.export_dir), configs)
        rows = [r for group in groups for r in group]
    output = directory / "results.tsv"
    with output.open("x") as dest:
        writer = csv.DictWriter(dest, rows[0], delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    report(output, test, configs)
    if args.archive:
        def content(file):
            ignore = {"train_seconds", "elapsed_seconds", "peak_rss_kib"}
            return [{k: v for k, v in row.items() if k not in ignore} for row in read(file)]
        if content(args.archive) != content(output):
            raise SystemExit("unmatched archive")
    if test:
        with (directory / "frequencies.tsv").open("x") as dest:
            subprocess.run([binary, "--duration-frequencies", args.books], stdout=dest, check=True)


if __name__ == "__main__":
    main()
