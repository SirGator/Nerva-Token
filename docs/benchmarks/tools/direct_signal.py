"""Reproduce the direct signal experiment in the repository root (Linux)."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from itertools import product
from pathlib import Path
import os
import shutil
import subprocess
import tempfile
import time

BOOKS = {
    11: "01b38ea4c710a84bc18d0bd41271a5a1a92b94e97b2812f4dece97d4a694725e",
    12: "e40a38f5da841f9fb6acc557355c447b7c2ccb56a208caf5fcf2b05081f14d42",
    55: "969bffab7740d4d8a0bac332d78bd0152ad4a40a2efc52f06c74a9bb6120be75",
}


def run_job(binary, books, args):
    path = binary.parent / ("-".join(args) + ".tsv")
    command = [binary, *args]
    if args[0] == "books":
        command.append(books)
    start = time.monotonic()
    with path.open("x") as output, subprocess.Popen(command, stdout=output) as child:
        _, status, usage = os.wait4(child.pid, 0)
        child.returncode = os.waitstatus_to_exitcode(status)
        if child.returncode:
            raise subprocess.CalledProcessError(child.returncode, command)
    elapsed = time.monotonic() - start
    with path.open() as result:
        rows = list(csv.DictReader(result, delimiter="\t"))
    for row in rows:
        row.update(elapsed_seconds=f"{elapsed:.6f}", peak_rss_kib=usage.ru_maxrss)
    print(path.stem, rows[-1]["nll"], flush=True)
    return rows


def jobs():
    return product(["stories", "books"], ["13501"], ["1", "3"], ["0.125", "0.02"],
                   ["0.001", "0.004"], ["shared", "cell"], ["validation"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--books", type=Path, default=Path("../../Messungen/token-text/gutenberg-prose"))
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--archive", type=Path)
    opt = parser.parse_args()
    for book, digest in BOOKS.items():
        raw = (opt.books / f"pg{book}.raw").read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            parser.error(f"unexpected book contents for pg{book}")
    subprocess.run(["cargo", "build", "--locked", "--release", "--example", "neural_signal"], check=True)
    directory = Path(tempfile.mkdtemp(prefix="direct-signal-"))
    print(directory, flush=True)
    binary = directory / "run"
    shutil.copy("target/release/examples/neural_signal", binary)
    with ThreadPoolExecutor(opt.jobs) as pool:
        results = pool.map(lambda args: run_job(binary, opt.books, args), jobs())
        rows = [row for group in results for row in group]
    output = directory / "results.tsv"
    with output.open("x") as dest:
        writer = csv.DictWriter(dest, rows[0], delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(output)
    if opt.archive:
        def content(path):
            with path.open() as handle:
                return [r[:-3] for r in csv.reader(handle, delimiter="\t")]
        if content(output) != content(opt.archive):
            raise SystemExit("different results outside timing and RSS columns")


if __name__ == "__main__":
    main()
