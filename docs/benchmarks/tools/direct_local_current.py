"""Measure currents and causal dependence on frozen direct ports after source selection."""
import argparse
import csv
import gzip
import hashlib
import math
import shutil
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import direct_local_polarity_books as cross
from direct_local_pairing import execute
from direct_data import read
from direct_stories import write

ROOT = cross.ROOT.with_name("direct-local-current")
ARMS = ("both", "neither", "zero")
TASKS = tuple(product(cross.SEEDS, ARMS))
ACTIONS = ("live", "drop_i", "drop_ep", "drop_en", "drop_ip", "drop_in",
           "drop_reversed", "stream_i")
MASS = ("ep", "en", "ip", "in")


def sources(root=cross.ROOT):
    digests = {}
    for r in read(root / "results.tsv"):
        key = int(r["seed"]), r["arm"]
        if digests.setdefault(key, r["sha256"]) != r["sha256"]:
            raise ValueError(f"inconsistent source for {key}")
    return digests


def collect(directory, books, models, jobs, *, root=cross.ROOT, tasks=TASKS):
    cross.verify_files(books, True)
    digests = sources(root)
    subprocess.run(["cargo", "build", "--release", "--locked", "--example", "neural_signal",
                    "--features", "checkpoint"], check=True)
    directory.mkdir()
    binary = directory / "neural_signal"
    shutil.copy("target/release/examples/neural_signal", binary)
    (directory / "engine.sha256").write_text(hashlib.sha256(binary.read_bytes()).hexdigest() + "\n")

    def assess(key):
        seed, arm = key
        path = models / f"{seed}-{arm}.nvt"
        if hashlib.sha256(path.read_bytes()).hexdigest() != digests[key]:
            raise ValueError(f"checkpoint changed for {key}")
        data, meta = execute([binary, "--library", "--current", books, path])
        meta.pop("command")
        (directory / f"{seed}-{arm}.tsv").write_text(data)
        print(seed, arm, meta["seconds"], flush=True)
        return dict(seed=seed, arm=arm, sha256=digests[key], **meta)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        write(directory / "resources.tsv", list(pool.map(assess, tasks)))
    cross.pack(directory / "results.tsv.gz", (dict(seed=s, arm=a, **r) for s, a in tasks
                                              for r in read(directory / f"{s}-{a}.tsv")))


def wiring(root=cross.ROOT, tasks=TASKS):
    contacts = defaultdict(list)
    with gzip.open(root / "channels.tsv.gz", "rt") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            key = int(r["seed"]), r["arm"]
            if key in tasks:
                contacts[key].extend(cross.parse_contacts(r).values())
    return {k: (len(v), sum((x-270) % 5 == 4 for x in v)) for k, v in contacts.items()}


def validate(r, expected):
    if (int(r["scored"]) != 22 or (int(r["contacts"]), int(r["inhibitory"])) != expected
            or not 0 <= float(r["max_error"]) <= .0001):
        raise ValueError("invalid graph, decision count or reconstruction")
    for group in MASS:
        if not 0 <= float(r[group]) < math.inf:
            raise ValueError("invalid current")
    live = int(r["live_hits"])
    if int(r["live_changes"]) != 0:
        raise ValueError("live decisions cannot change")
    for a in ACTIONS:
        loss, hits, changes = float(r[a+"_loss"]), int(r[a+"_hits"]), int(r[a+"_changes"])
        if (not 0 <= hits <= 22 or not abs(live-hits) <= changes <= min(22, 44-hits-live)
                or not (22-hits)*math.log(2)-1e-8 <= loss < math.inf):
            raise ValueError("invalid intervention scores")


def fraction(records, a, b):
    left, right = (math.fsum(float(r[k]) for r in records) for k in (a, b))
    return left / (left + right)


def audit(directory, *, root=cross.ROOT, tasks=TASKS):
    digests = sources(root)
    projections = wiring(root,tasks)
    engine = (directory / "engine.sha256").read_text().strip()
    if len(engine) != 64 or len(bytes.fromhex(engine)) != 32:
        raise ValueError("invalid build ID")
    resources = read(directory / "resources.tsv")
    for k, r in zip(tasks, resources, strict=True):
        if (k != (int(r["seed"]), r["arm"]) or digests[k] != r["sha256"]
                or not all(0 < float(r[v]) < math.inf for v in ("cpu_seconds", "seconds", "peak_rss_kib"))):
            raise ValueError("invalid resource or checkpoint data")
    data = defaultdict(list)
    with gzip.open(directory / "results.tsv.gz", "rt") as f:
        rows = csv.DictReader(f, delimiter="\t")
        for (key, b, j), r in zip(product(tasks, cross.TEST, range(0, 512, 4)), rows, strict=True):
            if key != (int(r["seed"]), r["arm"]) or b != int(r["book"]) or j != int(r["row"]):
                raise ValueError("unexpected checkpoint, book, or subsample")
            validate(r, projections[key])
            data[r["arm"]].append(r)
    print("seconds", sum(float(r["seconds"]) for r in resources), "CPU s",
          sum(float(r["cpu_seconds"]) for r in resources), "max KiB", max(int(r["peak_rss_kib"]) for r in resources))
    return data


def cost(rows, a):
    return math.fsum(float(r[a+"_loss"]) for r in rows) / (22*len(rows))


def summarize(rows):
    by_seed = [[r for r in rows if int(r["seed"]) == s] for s in cross.SEEDS]
    by_book = [[r for r in rows if int(r["book"]) == b] for b in cross.TEST]
    print("targets", len(rows)*22, "max error", max(float(r["max_error"]) for r in rows))
    for k in MASS:
        print(k, "sum absolute currents per target", math.fsum(float(r[k]) for r in rows)/(len(rows)*22))
    for a, b in (("en", "ep"), ("ip", "in")):
        if all(float(r[a]) == float(r[b]) == 0 for r in rows):
            print(a, "absent")
            continue
        ratios = [fraction(z, a, b) for z in by_seed]
        total = fraction(rows, a, b)
        count = sum(x >= .10 for x in ratios)
        print(a, "reversed", f"{total:.7f}", "seeds", count, "passes", total >= .10 and count >= 6,
              "range", min(ratios), max(ratios))
    for a in ACTIONS:
        avg = cost(rows, a)
        delta = avg-cost(rows, "live")
        hits, changes = (sum(int(r[a+"_"+k]) for r in rows) for k in ("hits", "changes"))
        effects = [[cost(x, a)-cost(x, "live") for x in group] for group in (by_seed, by_book)]
        wins = [sum(v > 0 for v in e) for e in effects]
        print(a, f"{avg:.7f} {delta:+.7f}", hits, changes, *wins)
        if a in ("drop_i", "stream_i"):
            print("  passes", delta >= .005 and wins[0] >= 6 and wins[1] >= 3)
            for e in effects:
                print(" ", " ".join(f"{v:+.6f}" for v in e))


def report(directory):
    for arm, rows in audit(directory).items():
        print(arm)
        summarize(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-dir", type=Path)
    parser.add_argument("--report", type=Path, default=ROOT)
    parser.add_argument("--books", type=Path)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.export_dir:
        if not args.books or not args.models:
            parser.error("collection requires --books and --models")
        collect(args.export_dir, args.books, args.models, args.jobs)
    report(args.export_dir or args.report)
