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
    command = [binary, *args[:7]]
    if len(args) > 7:
        command.extend(["--regions", args[7], path.with_suffix(".free")])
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
        if len(args) > 7:
            row["layout"] = args[7]
        row.update(elapsed_seconds=f"{elapsed:.6f}", peak_rss_kib=usage.ru_maxrss)
    print(path.stem, next(r["nll"] for r in reversed(rows) if r["stage"] != "no-write"), flush=True)
    return rows


def selection(path):
    with path.open() as handle:
        final = [row for row in csv.DictReader(handle, delimiter="\t")
                 if row["stage"] == "validation" and row["updates"] == "1024"]
    losses = {}
    for row in final:
        key = tuple(row[k] for k in ("gain", "temperature", "lr", "bias"))
        losses.setdefault(key, {})[row["data"]] = float(row["nll"])
    if len(final) != 32 or len(losses) != 16 or any(len(v) != 2 for v in losses.values()):
        raise ValueError("incomplete validation grid")
    return min(losses, key=lambda k: sum(losses[k].values()))


def confirmation(path):
    best = selection(path)
    print("Selected by validation NLL", best)
    arms = list(product(["1"], ["0.125"], ["0.001", "0.004"], ["shared", "cell"]))
    if best not in arms:
        arms.append(best)
    return ((corpus, str(seed), *arm, "test")
            for arm, corpus, seed in product(arms, ["stories", "books"], range(13501, 13504)))


def jobs():
    return product(["stories", "books"], ["13501"], ["1", "3"], ["0.125", "0.02"],
                   ["0.001", "0.004"], ["shared", "cell"], ["validation"])


def regions():
    return product(["stories", "books"], ["13501", "13502", "13503"], ["1"], ["0.125"],
                   ["0.004"], ["cell"], ["test"], ["seed", "balanced", "input", "output", "broad"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--books", type=Path, default=Path("../../Messungen/token-text/gutenberg-prose"))
    parser.add_argument("--jobs", type=int, default=6)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--regions", action="store_true", help="repeat H103, including free completions")
    group.add_argument("--confirm", type=Path, help="use this validation grid to select the NLL arm")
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
        queue = regions() if opt.regions else confirmation(opt.confirm) if opt.confirm else jobs()
        results = pool.map(lambda args: run_job(binary, opt.books, args), queue)
        rows = [row for group in results for row in group]
    output = directory / "results.tsv"
    with output.open("x") as dest:
        writer = csv.DictWriter(dest, rows[0], delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(output)
    if opt.regions:
        with (directory / "free.tsv").open("x") as dest:
            for index, file in enumerate(sorted(directory.glob("*.free"))):
                with file.open() as handle:
                    if index:
                        next(handle)
                    shutil.copyfileobj(handle, dest)
    if opt.archive:
        def content(path):
            with path.open() as handle:
                return [r[:-3] for r in csv.reader(handle, delimiter="\t")]
        if content(output) != content(opt.archive):
            raise SystemExit("different results outside timing and RSS columns")


if __name__ == "__main__":
    main()
