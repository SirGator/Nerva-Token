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

from direct_data import audit, fresh, volumes

BOOKS = {
    11: "01b38ea4c710a84bc18d0bd41271a5a1a92b94e97b2812f4dece97d4a694725e",
    12: "e40a38f5da841f9fb6acc557355c447b7c2ccb56a208caf5fcf2b05081f14d42",
    55: "969bffab7740d4d8a0bac332d78bd0152ad4a40a2efc52f06c74a9bb6120be75",
}


def run_job(binary, books, args, *, calibrate=False, endpoints=False):
    path = binary.parent / ("-".join(args) + ".tsv")
    command = [binary, *args[:7]]
    if len(args) > 7:
        command.extend(["--regions", args[7], path.with_suffix(".free")])
    if len(args) > 8:
        command.extend(["--rows", args[8]])
    if len(args) > 9:
        command.extend(["--memory", args[9]])
    if len(args) > 10:
        command.extend(["--endpoint-control" if endpoints else "--development", args[10]])
    if calibrate:
        command.extend(["--calibrate", path.with_suffix(".temperature")])
    if args[0] == "books":
        command.append(books)
    tags = {}
    if len(args) > 7:
        tags["layout"] = args[7]
    if len(args) > 8:
        tags["train_rows"] = args[8]
    return measure(command, path, tags)


def measure(command, path, tags):
    """Record elapsed time and per-child Linux peak RSS for a single TSV trial."""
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
        row.update(tags)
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


def timescales():
    for seed, profile in product(range(13701, 13704),
                                 ["shared", "local", "mid", "mixed", "fast-ports", "slow-ports"]):
        yield ("stories", str(seed), "2", "0.08", "0.008", "cell", "validation", "broad", "2048", profile)
        yield ("books", str(seed), "3", "0.02", "0.004", "cell", "validation", "broad", "2048", profile)


def prose_search():
    return product(["books"], ["13801"], ["2", "3", "4"], ["0.01", "0.02", "0.04"],
                   ["0.001", "0.002", "0.004", "0.008"], ["cell"], ["validation"], ["broad"], ["2048"])


def prose_confirm(path):
    final = audit(path, None, prose_search(), "validation")
    winner = min(final, key=lambda row: float(row["nll"]))
    chosen = tuple(winner[k] for k in ("gain", "temperature", "lr"))
    print("Selected", chosen, winner["nll"], flush=True)
    for arm in dict.fromkeys([("3", "0.02", "0.004"), chosen]):
        for seed in range(13802, 13805):
            yield ("books", str(seed), *arm, "cell", "book-test", "broad", "2048")


def development():
    for seed, arm in product(range(14101, 14104), ["fixed", "oja", "growth", "formation", "full"]):
        for corpus, gain, temp in [("stories", "2", "0.08"), ("books", "3", "0.02")]:
            yield (corpus, str(seed), gain, temp, "0.008", "cell", "validation", "broad", "2048", "shared", arm)


def endpoints():
    arms = ["oja", "random", "random-source", "random-target", "formation", "within"]
    for seed, arm in product(range(14201, 14206), arms):
        for corpus, gain, temp in [("stories", "2", "0.08"), ("books", "3", "0.02")]:
            yield (corpus, str(seed), gain, temp, "0.008", "cell", "validation", "broad", "2048", "shared", arm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--books", type=Path, default=Path("../../Messungen/token-text/gutenberg-prose"))
    parser.add_argument("--jobs", type=int, default=6)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--fresh", nargs=2, type=Path, metavar=("VALIDATION", "FREE"),
                       help="select by validation and compare volumes on new inputs")
    group.add_argument("--prose-confirm", type=Path, help="compare selected prose configuration against baseline")
    group.add_argument("--prose-search", action="store_true", help="compare training signal parameters on prose")
    group.add_argument("--calibrate", action="store_true", help="fit temperature on validation logits only")
    group.add_argument("--endpoints", action="store_true", help="compare H108 contact selection at equal budgets")
    group.add_argument("--development", action="store_true", help="compare H108 structural development arms")
    group.add_argument("--timescales", action="store_true", help="compare individual cell memory factors")
    group.add_argument("--volumes", action="store_true", help="compare distinct training set sizes")
    group.add_argument("--regions", action="store_true", help="repeat H103, including free completions")
    group.add_argument("--confirm", type=Path, help="use this validation grid to select the NLL arm")
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--free-archive", type=Path)
    parser.add_argument("--temperature-archive", type=Path)
    opt = parser.parse_args()
    if opt.temperature_archive and not opt.calibrate:
        parser.error("--temperature-archive requires --calibrate")
    if opt.free_archive and not (opt.regions or opt.volumes or opt.fresh or opt.timescales or opt.development or opt.endpoints):
        parser.error("--free-archive requires a trial with free generation")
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
        if opt.endpoints:
            queue = endpoints()
        elif opt.development:
            queue = development()
        elif opt.prose_confirm:
            queue = list(prose_confirm(opt.prose_confirm))
        elif opt.prose_search:
            queue = prose_search()
        elif opt.calibrate:
            queue = (("books", str(seed), "3", "0.02", "0.004", "cell", "validation", "broad", n)
                     for n, seed in product(["256", "1024", "2048"], range(13601, 13604)))
        elif opt.timescales:
            queue = timescales()
        elif opt.fresh:
            queue = list(fresh(*opt.fresh))
        elif opt.volumes:
            queue = volumes()
        elif opt.regions:
            queue = regions()
        elif opt.confirm:
            queue = confirmation(opt.confirm)
        else:
            queue = jobs()
        results = pool.map(lambda args: run_job(binary, opt.books, args, calibrate=opt.calibrate,
                                                endpoints=opt.endpoints), queue)
        rows = [row for group in results for row in group]
    output = directory / "results.tsv"
    with output.open("x") as dest:
        writer = csv.DictWriter(dest, rows[0], delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(output)
    if opt.regions or opt.volumes or opt.fresh or opt.timescales or opt.development or opt.endpoints:
        with (directory / "free.tsv").open("x") as dest:
            for index, file in enumerate(sorted(directory.glob("*.free"))):
                with file.open() as handle:
                    header = next(handle)
                    if not index:
                        dest.write(("run\t" if not opt.regions else "") + header)
                    for line in handle:
                        dest.write((file.stem + "\t" if not opt.regions else "") + line)
        if opt.free_archive and (directory / "free.tsv").read_bytes() != opt.free_archive.read_bytes():
            raise SystemExit("different free generations")
    if opt.calibrate:
        with (directory / "temperature.tsv").open("x") as dest:
            for index, file in enumerate(sorted(directory.glob("*.temperature"))):
                with file.open() as handle:
                    header = next(handle)
                    if not index:
                        dest.write("seed\ttrain_rows\t" + header)
                    seed, n = file.stem.split("-")[1], file.stem.split("-")[-1]
                    for line in handle:
                        dest.write(f"{seed}\t{n}\t{line}")
        if opt.temperature_archive and (directory / "temperature.tsv").read_bytes() != opt.temperature_archive.read_bytes():
            raise SystemExit("different calibration results")
    if opt.archive:
        def content(path):
            with path.open() as handle:
                ignore = {"train_seconds", "elapsed_seconds", "peak_rss_kib"}
                return [{k: v for k, v in r.items() if k not in ignore}
                        for r in csv.DictReader(handle, delimiter="\t")]
        if content(output) != content(opt.archive):
            raise SystemExit("different results outside timing and RSS columns")


if __name__ == "__main__":
    main()
