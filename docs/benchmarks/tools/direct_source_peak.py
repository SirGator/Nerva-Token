"""Presynaptic response maxima in direct tanh language training."""
from itertools import product
from pathlib import Path
from statistics import mean
import argparse
import hashlib
import shutil
import subprocess

from direct_data import read
from direct_stories import write
import direct_library as lib
import direct_passes as passes

ROOT = lib.ROOT / "direct-source-peak"
BASE = (0, .5)
GRID = (BASE, (0, 0), (0, -.5), (0, -1.6), (0, 1.6), (2, 0), (2, -.5), (2, -2.5), (2, 2.5))
PLAN = (1, 16)


def setup(winner):
    if winner is None:
        return GRID, range(16426, 16429), lib.VALID, "validation"
    if winner not in GRID or winner[1] >= 0:
        raise ValueError("unrecognized negative-gain selection")
    return (winner, BASE, (winner[0], 0)), range(16429, 16434), passes.TEST, "test"


def collect(directory, books, winner):
    arms, seeds, titles, stage = setup(winner)
    passes.verify_files(books, bool(winner))
    directory.mkdir()
    binary = directory / "neural_signal"
    if not winner:
        subprocess.run(["cargo", "build", "--release", "--locked", "--example", "neural_signal",
                        "--features", "cuda,checkpoint"], check=True)
        shutil.copy("target/release/examples/neural_signal", binary)
    else:
        selected = directory.parent / "selection"
        shutil.copy(selected / "neural_signal", binary)
        if hashlib.sha256(binary.read_bytes()).hexdigest() != (selected / "engine.sha256").read_text().strip():
            raise ValueError("executable changed")
    (directory / "engine.sha256").write_text(hashlib.sha256(binary.read_bytes()).hexdigest()+"\n")
    with (directory / "frequencies.tsv").open("x") as f:
        subprocess.run([binary, "--library", "--passes", "1", "16", "--frequencies", passes.STRATEGY,
                        stage, books], stdout=f, check=True)
    passes.controls(directory, titles, stage)
    rows = []
    for i, seed in enumerate(seeds):
        for bias, gain in arms[i:] + arms[:i]:
            name = f"transfer-{seed}-b{bias:g}-g{gain:g}"
            path, archive = directory / (name+".tsv"), directory / (name+".nvt")
            cmd = [binary, "--library", "--routing", str(bias), str(gain), "--drive", "4", ".02", "1",
                   "--passes", "1", "16", "--cuda-reuse", "0", "128", "16", str(seed),
                   *map(str, passes.GRAPH), passes.STRATEGY, stage, books, archive]
            result = lib.measure(cmd, path, archive)
            write(directory / (name+".meta"), result)
            rows.extend(dict(passes=1, batch=16, **r) for r in result)
    write(directory / "results.tsv", rows)


def assess(losses, seeds, titles, winner=None):
    if winner is None:
        winner = min((pair for pair in GRID if pair[1]<0), key=lambda a: mean(losses[a].values()))
    passed = True
    for other in (BASE, (winner[0], 0)):
        values = {k:v-losses[winner][k] for k,v in losses[other].items()}
        by_seed = [mean(values[s,b] for b in titles) for s in seeds]
        by_title = [mean(values[s,b] for s in seeds) for b in titles]
        good = (mean(by_seed) >= .02 and sum(x>0 for x in by_seed)>=min(4,len(seeds))
                and sum(x>0 for x in by_title)>=len(titles)-1)
        print(other, "minus", winner, mean(by_seed), "graph", lib.fmt(by_seed),
              "books", lib.fmt(by_title), "passes", good)
        passed &= good
    return winner, passed


def audit(directory, winner=None):
    arms, seeds, titles, stage = setup(winner)
    digest = (directory / "engine.sha256").read_text().strip()
    if len(bytes.fromhex(digest))!=32 or (winner and digest !=
            (directory.parent / "selection" / "engine.sha256").read_text().strip()):
        raise ValueError("invalid or unmatched engine")
    records, budgets = {a:[] for a in arms}, {}
    for r in read(directory / "results.tsv"):
        key = float(r["source_bias"]),float(r["source_gain"])
        seed = int(r["seed"])
        if (key not in records or (int(r["ticks"]),float(r["temperature"]),float(r["input_gain"]))!=(4,.02,1)
                or budgets.setdefault(seed,r["weight_budget"]) != r["weight_budget"]
                or (int(r["updates"])==0 and float(r["memory"])!=.3)):
            raise ValueError("transfer altered another condition")
        records[key].append(r)
    losses = {}
    last = []
    passes.controls(directory,titles,stage)
    for a in arms:
        runs = passes.validate(records[a], [PLAN], seeds, bool(winner))
        def curve(s, b, step=1024, which=stage):
            return runs[PLAN,s][which,step,b]
        dev = [mean(float(curve(s,b,k,"validation")["nll"]) for s,b in product(seeds,lib.VALID))
               for k in passes.steps(*PLAN)]
        losses[a] = {(s,b):float(curve(s,b)["nll"]) for s,b in product(seeds,titles)}
        hits = sum(int(curve(s,b)["hits"]) for s,b in product(seeds,titles))
        n = sum(int(curve(s,b)["scored"]) for s,b in product(seeds,titles))
        last.extend(curve(s,titles[0]) for s in seeds)
        print(a, lib.fmt(dev), "end", mean(losses[a].values()), hits, f"{hits/n:.4%}",
              "train s", mean(float(curve(s,titles[0])["train_seconds"]) for s in seeds))
        if winner:
            print("no-write",mean(float(curve(s,b,which="no-write")["nll"]) for s,b in product(seeds,titles)))
    print("seconds",sum(float(r["elapsed_seconds"]) for r in last),
          "RSS KiB",max(int(r["peak_rss_kib"]) for r in last),"observed MiB",max(int(r["sampled_peak_mib"]) for r in last))
    return assess(losses, seeds, titles, winner)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--books", type=Path, default=Path("../../Messungen/token-text/gutenberg-expanded"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--export-dir", type=Path)
    group.add_argument("--report", type=Path, default=ROOT)
    args = parser.parse_args()
    base = args.export_dir or args.report
    if args.export_dir:
        base.mkdir()
        collect(base/"selection", args.books, None)
    selected, good = audit(base/"selection")
    if good:
        if args.export_dir:
            collect(base/"confirmation", args.books, selected)
        audit(base/"confirmation", selected)
