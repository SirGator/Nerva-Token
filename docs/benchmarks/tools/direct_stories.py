"""Reproduce the trained word demo and compare decoded continuations."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import csv
import hashlib
import os
import shutil
import subprocess
import time

from direct_data import read


def measure(binary, args, output):
    start = time.monotonic()
    with output.open("x") as handle, subprocess.Popen([binary, *args], stdout=handle) as child:
        _, status, usage = os.wait4(child.pid, 0)
        child.returncode = os.waitstatus_to_exitcode(status)
        if child.returncode:
            raise subprocess.CalledProcessError(child.returncode, args)
    return time.monotonic() - start, usage.ru_maxrss


def train_and_score(binary, seed):
    graph = binary.parent / f"stories-{seed}.nvt"
    train = binary.parent / f"training-{seed}.tsv"
    test = binary.parent / f"generation-{seed}.tsv"
    seconds, memory = measure(binary, ["--train-stories", graph, str(seed)], train)
    elapsed, rss = measure(binary, ["--score-stories", graph], test)
    print(graph, hashlib.sha256(graph.read_bytes()).hexdigest(), flush=True)
    metadata = dict(seed=seed, bytes=graph.stat().st_size, train_seconds=f"{seconds:.6f}",
                    train_rss_kib=memory, score_seconds=f"{elapsed:.6f}", score_rss_kib=rss)
    return metadata, [dict(seed=seed, **r) for r in read(test)]


def write(path, records):
    with path.open("x") as dest:
        writer = csv.DictWriter(dest, records[0], delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="new directory for the three model archives")
    parser.add_argument("--archive", type=Path)
    opt = parser.parse_args()
    subprocess.run(["cargo", "build", "--locked", "--release", "--features", "checkpoint",
                    "--example", "neural_signal"], check=True)
    opt.directory.mkdir(parents=True)
    binary = opt.directory.resolve() / "neural_signal"
    shutil.copy("target/release/examples/neural_signal", binary)
    with ThreadPoolExecutor(3) as pool:
        results = list(pool.map(lambda seed: train_and_score(binary, seed), range(13601, 13604)))
    metadata = [m for m, _ in results]
    rows = [r for _, data in results for r in data]
    write(binary.parent / "resources.tsv", metadata)
    write(binary.parent / "generations.tsv", rows)
    prior = read(Path(__file__).resolve().parents[1] / "direct-data-test-free.tsv")
    expected = [(int(r["seed"]), r["row"], r["prompt"], r["continuation"]) for r in prior
                if r["run"].endswith("-1024")]
    greedy = [(r["seed"], r["row"], r["prompt"], r["continuation"]) for r in rows if r["mode"] == "greedy"]
    if len(expected) != 384 or expected != greedy:
        raise ValueError("the restored graph must reproduce all 384 previous greedy outputs")
    if opt.archive and opt.archive.read_bytes() != (binary.parent / "generations.tsv").read_bytes():
        raise ValueError("different decoded sentences")
    for mode in ("greedy", "native", "p95", "p90", "p80", "cold"):
        valid = verbs = both = 0
        diversity = []
        for seed in range(13601, 13604):
            g = [r for r in rows if r["mode"] == mode and r["seed"] == seed]
            if [int(r["row"]) for r in g] != list(range(128)):
                raise ValueError("missing prompt")
            pairs = zip(g[::2], g[1::2])
            valid += sum(int(r["valid"]) for r in g)
            verbs += sum(int(r["verb"]) for r in g)
            both += sum(int(l["valid"]) * int(r["valid"]) for l, r in pairs)
            diversity.append(len({tuple(r["continuation"].split()[1:7]) for r in g if r["valid"] == "1"}))
        print(mode, valid, verbs, both, diversity)


if __name__ == "__main__":
    main()
