"""Cross history and current token for both the reference and a selected alternative."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import argparse
import hashlib
import shutil
import subprocess
import tempfile

import direct_drive
import direct_intrinsic
import direct_routing
from direct_data import read
from direct_interaction import BOOKS, MODES, check_projections, lib
from direct_stories import measure, write

STUDIES = {"drive": direct_drive, "intrinsic": direct_intrinsic, "routing": direct_routing}


def references(study, selection, replication):
    best, passed = study.audit(selection)
    if replication:
        if not passed:
            raise ValueError("the selection did not qualify for replication")
        study.audit(replication, best)
    seeds, _ = study.plan(best if replication else None)
    arms = {"base": study.BASE, "selected": best}
    refs = {tag: {} for tag in arms}
    for r in read((replication or selection) / "results.tsv"):
        if r["updates"] != "4096":
            continue
        for tag, profile in arms.items():
            if study.profile(r) == profile:
                key = int(r["seed"]), 0, int(r["book"])
                if key in refs[tag]:
                    raise ValueError("duplicate final scores")
                refs[tag][key] = r
    for records in refs.values():
        if records.keys() != set(product(seeds, [0], BOOKS)):
            raise ValueError("incomplete reference table")
    return seeds, arms, refs


def run(study, directory, books, models, jobs, comparison):
    seeds, arms, refs = comparison
    lib.verify_files(books, False)
    subprocess.run(["cargo", "build", "--release", "--locked", "--example", "neural_signal",
                    "--features", "checkpoint"], check=True)
    binary = directory / "neural_signal"
    shutil.copy("target/release/examples/neural_signal", binary)

    def evaluate(key):
        seed, tag, mode = key
        source = models / (study.name(seed, arms[tag]) + ".nvt")
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        if digest != refs[tag][seed, 0, BOOKS[0]]["sha256"]:
            raise ValueError("the model differs from its original archive")
        out = directory / f"{seed}-{tag}-{mode}.tsv"
        seconds, peak = measure(binary, ["--library", "--interaction", books, source, mode], out)
        print(seed, tag, mode, f"{seconds:.2f} s", flush=True)
        return [dict(seed=seed, profile=tag, sha256=digest, elapsed_seconds=f"{seconds:.6f}",
                     peak_rss_kib=peak, **r) for r in read(out)]

    with ThreadPoolExecutor(jobs) as pool:
        rows = list(pool.map(evaluate, product(seeds, arms, MODES)))
    write(directory / "results.tsv", [r for group in rows for r in group])


def summarize(directory, comparison):
    seeds, arms, refs = comparison
    conditions = list(product(seeds, [0], MODES))
    rows = read(directory / "results.tsv")
    if set(r["profile"] for r in rows) != set(arms):
        raise ValueError("unmatched profiles")
    results = []
    for tag in arms:
        print(tag, arms[tag])
        subset = [r for r in rows if r["profile"] == tag]
        summary = check_projections(subset, refs[tag], conditions)
        results.extend(dict(profile=tag, **r) for r in summary)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=STUDIES)
    parser.add_argument("selection", type=Path)
    parser.add_argument("--replication", type=Path)
    parser.add_argument("--books", type=Path, default=Path("../../Messungen/token-text/gutenberg-expanded"))
    parser.add_argument("--jobs", type=int, default=2)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--report", type=Path)
    group.add_argument("--models", type=Path)
    args = parser.parse_args()
    study = STUDIES[args.study]
    comparison = references(study, args.selection, args.replication)
    if args.report:
        summary = summarize(args.report, comparison)
        if read(args.report / "summary.tsv") != [{k: str(v) for k, v in r.items()} for r in summary]:
            raise ValueError("inconsistent interaction summary")
        return
    directory = Path(tempfile.mkdtemp(prefix="nerva-cell-interaction-"))
    print(directory, flush=True)
    run(study, directory, args.books, args.models, args.jobs, comparison)
    write(directory / "summary.tsv", summarize(directory, comparison))


if __name__ == "__main__":
    main()
