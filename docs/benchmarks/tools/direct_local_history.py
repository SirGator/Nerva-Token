"""Crossover between the neuronal histories and temporary edge traces of paired prose."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from itertools import product
import math
from pathlib import Path
import shutil
from statistics import mean
import subprocess

from direct_interaction import POSITIONS
from direct_local_interaction import (ARCHIVES, BOOKS, ROOT as PREVIOUS, SEEDS,
                                      checkpoints, lib, measure, paired, read, write)

ROOT = lib.ROOT / "direct-local-history"
GROUPS = ("signed", "late")
ARMS = ("O", "T", "R", "A")
KEEP = (0, 1, 2, 3, 4, 6, 9, 11)
TASKS = tuple(product(SEEDS, GROUPS))


def collect(directory, books, models, jobs):
    lib.verify_files(books, False)
    digests = checkpoints()
    directory.mkdir(parents=True)
    subprocess.run(["cargo", "build", "--release", "--locked", "--example", "neural_signal",
                    "--features", "checkpoint"], check=True)
    binary = directory / "neural_signal"
    shutil.copy("target/release/examples/neural_signal", binary)
    (directory / "engine.sha256").write_text(hashlib.sha256(binary.read_bytes()).hexdigest() + "\n")

    def evaluate(task):
        seed, group = task
        name = f"NERVA-Token-Local-{ARCHIVES[group][1]}-{SEEDS[0]}"
        model = models / name / f"{seed}-both.nvt"
        digest = hashlib.sha256(model.read_bytes()).hexdigest()
        if digest != digests[group, "both", seed]:
            raise ValueError(f"checkpoint changed for {task}")
        out = directory / f"{seed}-{group}.tsv"
        seconds, peak = measure(binary, ["--library", "--exchange-history", books, model], out)
        print(*task, f"{seconds:.2f} s", flush=True)
        return [dict(group=group, seed=seed, sha256=digest, elapsed_seconds=f"{seconds:.6f}",
                     peak_rss_kib=peak, **r) for r in read(out)]

    with ThreadPoolExecutor(jobs) as pool:
        rows = list(pool.map(evaluate, TASKS))
    write(directory / "results.tsv", [r for group in rows for r in group])


def previous():
    return {(r["group"],int(r["seed"]),int(r["book"]),int(r["at"])): r
            for r in read(PREVIOUS/"results.tsv") if r["group"] in GROUPS and r["arm"] == "both"
            and r["mode"] == "live"}


def validate(rows, reference, seeds=SEEDS):
    digests = checkpoints()
    data, resources = {}, {}
    expected = set(product(GROUPS,seeds,BOOKS,POSITIONS,KEEP,ARMS))
    for r in rows:
        key = g,s,b,t,k,a = (r["group"], int(r["seed"]), int(r["book"]), int(r["at"]),
                             int(r["keep"]), r["arm"])
        if key not in expected or key in data:
            raise ValueError(f"unknown or duplicate row {key}")
        origin = reference[g,s,b,t]
        costs = float(r["elapsed_seconds"]), int(r["peak_rss_kib"])
        nll, hits = float(r["nll"]), int(r["hits"])
        kl, changes = float(r["kl"]), int(r["changed"])
        if (r["sha256"] != digests[g,"both",s] or origin["sha256"] != r["sha256"]
                or not all(0 < x < math.inf for x in costs) or resources.setdefault((g,s),costs) != costs
                or int(r["scored"]) != 256 or not (0 <= hits <= 256 and 0 <= changes <= 256)
                or not (0 <= nll < math.inf and -1e-10 <= kl < math.inf)
                or abs(hits - int(origin["hits"])) > changes):
            raise ValueError(f"invalid probe {key}")
        if (a == "O" or k == 0 and a == "T") and (abs(nll-float(origin["nll"])) > 1e-9
                or hits != int(origin["hits"]) or kl != 0 or changes):
            raise ValueError(f"unchanged target differs from the original {key}")
        data[key] = (nll,hits,changes,kl)
    if set(data) != expected:
        raise ValueError("incomplete exchange")
    for x in product(GROUPS,seeds,BOOKS,POSITIONS):
        if data[*x,0,"R"] != data[*x,0,"A"]:
            raise ValueError(f"instantaneous response to trace exchange {x}")
    return data, resources


def effects(o,t,r,a):
    return {"all":a-o, "trace":(t-o+a-r)/2, "rest":(r-o+a-t)/2, "interaction":a-r-t+o}


def summary(data, g, k):
    out = {}
    for a in ARMS:
        sample = [data[g,s,b,t,k,a] for s,b,t in product(SEEDS,BOOKS,POSITIONS)]
        loss, hits, changes, kl = zip(*sample, strict=True)
        out[a] = (mean(loss),sum(hits),sum(changes),mean(kl))
    by_target = {(s,b,t):effects(*(data[g,s,b,t,k,a][0] for a in ARMS))
                 for s,b,t in product(SEEDS,BOOKS,POSITIONS)}
    scores = {name:{(s,b):mean(by_target[s,b,t][name] for t in POSITIONS)
                    for s,b in product(SEEDS, BOOKS)} for name in effects(0,0,0,0)}
    return out, scores


def report(directory):
    if len(bytes.fromhex((directory/"engine.sha256").read_text())) != 32:
        raise ValueError("invalid binary checksum")
    data, resources = validate(read(directory/"results.tsv"), previous())
    print("seconds",sum(t for t,_ in resources.values()),"peak KiB",max(k for _,k in resources.values()))
    for g in GROUPS:
        for k in KEEP:
            outcomes, scores = summary(data,g,k)
            print(g, k, *(f"{name}={mean(rows.values()):.8f}" for name,rows in scores.items()))
            print("  ", *(f"{a}={loss:.8f}/{hits}/{changed}/{kl:.10f}"
                           for a,(loss,hits,changed,kl) in outcomes.items()))
            if k == 3:
                for name,limit in [("all",.02),("trace",.005)]:
                    print(g,name,"passed",paired(scores[name],name,limit))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--books", type=Path, default=Path("../../Messungen/token-text/gutenberg-expanded"))
    parser.add_argument("--models", type=Path, default=Path("../../Messungen"))
    parser.add_argument("--jobs", type=int, default=6)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--export-dir", type=Path)
    group.add_argument("--report", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.export_dir:
        collect(args.export_dir, args.books, args.models, args.jobs)
    report(args.export_dir or args.report)
