"""Relearn the same direct text task with controlled changes to the E/I projection."""
import argparse
import csv
import gzip
import hashlib
from itertools import product
from pathlib import Path
import shutil
import subprocess
from statistics import mean

import direct_local_polarity_books as cross
from direct_local_polarity_books import SEEDS, TEST, STEPS, GRAPH, STRATEGY, lib
from direct_data import read
from direct_stories import write

ROOT = cross.ROOT.with_name("direct-local-retrain")
ARMS = ("prune-i", "refill-e", "prune-e")
REPLAY = SEEDS[0], "both"
TASKS = (REPLAY, *product(SEEDS, ARMS))


def check_replay(rows):
    source = [r for r in read(cross.ROOT / "results.tsv") if (int(r["seed"]), r["arm"]) == REPLAY]
    ignore = {"train_seconds", "elapsed_seconds", "peak_rss_kib", "samples", "sampled_peak_mib"}
    for x, y in zip(source, rows, strict=True):
        if x.keys() != y.keys() or any(x[k] != str(y[k]) for k in x.keys()-ignore):
            raise ValueError(f"unmatched replay on {x['stage']}/{x['book']}")


def prepare(directory, books):
    cross.verify_files(books, True)
    _, sources = cross.growth(cross.ROOT, SEEDS)
    subprocess.run(["cargo", "build", "--release", "--locked", "--example", "neural_signal",
                    "--features", "cuda,checkpoint"], check=True)
    directory.mkdir()
    binary = directory / "neural_signal"
    shutil.copy("target/release/examples/neural_signal", binary)
    (directory / "engine.sha256").write_text(hashlib.sha256(binary.read_bytes()).hexdigest() + "\n")
    with gzip.open(cross.ROOT / "growth.tsv.gz", "rt") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    for s in SEEDS:
        path = directory / f"{s}.growth"
        write(path, [{k:v for k,v in r.items() if k != "seed"} for r in rows if int(r["seed"]) == s])
        if hashlib.sha256(path.read_bytes()).hexdigest() != sources[s]["sha256"]:
            raise ValueError("formation history changed")
    return binary


def collect(directory, books):
    binary = prepare(directory, books)
    output = []
    order = [REPLAY]
    for i, seed in enumerate(SEEDS):
        j = i % len(ARMS)
        order.extend((seed, a) for a in ARMS[j:] + ARMS[:j])
    for seed, arm in order:
        path = directory / f"{seed}-{arm}.tsv"
        archive = path.with_suffix(".nvt")
        cmd = [binary, "--library", "--cross", arm, "--passes", "1", "16", "--cuda-reuse",
               "0", "128", "16", str(seed), *map(str, GRAPH), STRATEGY, "test", books, archive]
        rec = lib.measure(cmd, path, archive)
        write(path.with_suffix(".meta"), rec)
        if (seed, arm) == REPLAY:
            check_replay(rec)
        output.extend(rec)
    write(directory / "results.tsv", output)
    cross.pack(directory / "channels.tsv.gz", (dict(seed=s, arm=a, **r) for s,a in TASKS
                                              for r in read(directory / f"{s}-{a}.channels")))


def check_projection(history, receiver, arm, actual):
    start = 32001+(receiver-135)*80
    expected = {start+i: x for i, (_, x, _, _) in enumerate(history)}
    inhibitory = {k:v for k,v in expected.items() if (v-270) % 5 == 4}
    excitatory = {k:v for k,v in expected.items() if k not in inhibitory}
    matches = {
        "both": actual == expected,
        "prune-i": actual == excitatory,
        "refill-e": (actual.keys() == expected.keys() and excitatory.items() <= actual.items()
                     and all((v-270) % 5 != 4 for v in actual.values())),
        "prune-e": (inhibitory.items() <= actual.items() <= expected.items()
                    and len(actual) == len(excitatory))
    }
    if not matches[arm]:
        raise ValueError(f"unmatched projection at {receiver}, {arm}")


def projections(directory, history, tasks=TASKS):
    counts, seen = dict.fromkeys(tasks, 21200), set()
    with gzip.open(directory / "channels.tsv.gz", "rt") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            key = s, a = int(r["seed"]), r["arm"]
            j = int(r["receiver"])
            if key not in counts or (key, j) in seen or j not in range(135, 270):
                raise ValueError("unexpected projection")
            row = cross.parse_contacts(r)
            check_projection(history[s, j], j, a, row)
            seen.add((key, j))
            counts[key] += len(row)
    if len(seen) != len(tasks)*135:
        raise ValueError("missing receiver")
    return counts


def contrast(nll, accuracy, a, b):
    delta = {k:x-nll[b][k] for k,x in nll[a].items()}
    avg = mean(delta.values())
    change = accuracy[a]-accuracy[b]
    nets = [mean(delta[s,k] for k in TEST) for s in SEEDS]
    texts = [mean(delta[s,k] for s in SEEDS) for k in TEST]
    def decision(sign):
        return (sign*avg >= .005 and sum(sign*x>0 for x in nets)>=6 and sum(sign*x>0 for x in texts)>=3)
    compensated = (avg < .005 and sum(x<.005 for x in nets)>=6 and sum(x<.005 for x in texts)>=3
                   and change >= -.0025)
    print(a, "-", b, avg, f"{change:+.5%}", "disadvantage", decision(1), "advantage", decision(-1),
          "compensation", compensated)
    print("graphs", lib.fmt(nets), "books", lib.fmt(texts))
    return decision(1), decision(-1), compensated


def audit(directory):
    if len(bytes.fromhex((directory/"engine.sha256").read_text())) != 32:
        raise ValueError("missing build ID")
    history, formation = cross.growth(cross.ROOT, SEEDS)
    counts = projections(directory, history)
    print("removed I contacts", sum(counts[s,"refill-e"]-counts[s,"prune-i"] for s in SEEDS))
    curves = cross.validate(read(directory/"results.tsv"), SEEDS, formation, projections=counts)
    check_replay(curves[REPLAY].values())
    if (directory / "pilot.tsv").exists():
        check_replay(read(directory / "pilot.tsv"))
    last = [list(r.values())[-1] for r in curves.values()]
    print("total seconds incl replay", sum(float(r["elapsed_seconds"]) for r in last),
          "peak KiB", max(int(r["peak_rss_kib"]) for r in last),
          "sampled MiB", max(int(r["sampled_peak_mib"]) for r in last))
    old = cross.validate(read(cross.ROOT / "results.tsv"), SEEDS, formation)
    nll, accuracy = {}, {}
    for arm in ("both", *ARMS):
        def row(s,b,stage="test",step=1024):
            return (old if arm == "both" else curves)[s,arm][stage,step,b]
        v = [mean(float(row(s,b,"validation",k)["nll"]) for s,b in product(SEEDS,lib.VALID)) for k in STEPS]
        nll[arm] = {(s,b):float(row(s,b)["nll"]) for s,b in product(SEEDS, TEST)}
        hits = sum(int(row(s,b)["hits"]) for s,b in nll[arm])
        accuracy[arm] = hits / (len(nll[arm])*11264)
        off = mean(float(row(s,b,"no-write")["nll"]) for s,b in nll[arm])
        seconds = mean(float(row(s,TEST[0])["train_seconds"]) for s in SEEDS)
        print(arm, lib.fmt(v), mean(nll[arm].values()), hits, f"{accuracy[arm]:.6%}", "no-write", off, "s", seconds)
    for a,b in (("prune-i", "both"), ("refill-e","both"), ("prune-i","prune-e")):
        contrast(nll, accuracy, a, b)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--books", type=Path, default=Path("../../Messungen/token-text/gutenberg-expanded"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--export-dir", type=Path)
    group.add_argument("--report", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.export_dir:
        collect(args.export_dir.resolve(), args.books)
    audit(args.export_dir or args.report)
