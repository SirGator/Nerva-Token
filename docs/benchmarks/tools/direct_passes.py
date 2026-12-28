"""Duration and gradient batch at fixed unique text volume, including frozen controls."""
from itertools import product
from pathlib import Path
from statistics import mean
import argparse
import hashlib
import math
import shutil
import subprocess
import tempfile

import direct_library as lib
from direct_balance import confirmed
from direct_data import read
from direct_stories import write

ROOT = lib.ROOT
TEST = (174, 2701, 1400, 1184)
PLANS = tuple(product((1, 4, 12), (4, 16)))
BASE = PLANS[0]
GRAPH = (526, 2, "loop")
STRATEGY = "interleaved"
ROWS = 16384
GOALS = ROWS * 22


def plan(winner):
    if winner is None:
        return PLANS, range(14811, 14814), lib.VALID, "validation"
    if winner not in PLANS:
        raise ValueError("unrecognized selection")
    return tuple(dict.fromkeys((BASE, winner))), range(14814, 14817), TEST, "test"


def verify_files(directory, test):
    lib.verify_files(directory, False)
    if not test:
        return
    lines = (ROOT / "direct-passes.sha256").read_text().splitlines()
    if [line.split()[1] for line in lines] != [f"pg{i}.raw" for i in TEST]:
        raise ValueError("unexpected held books")
    for line in lines:
        digest, name = line.split()
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"source mismatch for {name}")


def steps(passes, batch):
    size = ROWS // batch
    n = passes * size
    return sorted({n//4, n//2, *range(0, n+1, size)})


def stages(config, test):
    checkpoints = steps(*config)
    values = [("validation", step, book) for step, book in product(checkpoints, lib.VALID)]
    if test:
        values += [(s, checkpoints[-1], book) for s, book in product(("test", "no-write"), TEST)]
    return values


def controls(directory, books, stage):
    expected = set(product(range(1, 5), books))
    seen = {}
    for row in read(directory / "frequencies.tsv"):
        key = int(row["order"]), int(row["book"])
        count = 5632 if stage == "validation" else 11264
        if (key not in expected or key in seen or row["strategy"] != STRATEGY or row["stage"] != stage
                or int(row["train_targets"]) != GOALS or int(row["scored"]) != count
                or not 0 <= int(row["hits"]) <= count or not 0 <= float(row["nll"]) < math.inf):
            raise ValueError(f"invalid frequency control {key}")
        seen[key] = row
    if seen.keys() != expected:
        raise ValueError("incomplete matched controls")
    losses = {}
    for i in range(1, 5):
        losses[i] = mean(float(seen[i, b]["nll"]) for b in books)
        hits = sum(int(seen[i, b]["hits"]) for b in books)
        print("order", i, f"{losses[i]:.6f}", "hits", hits, f"{hits/(count*len(books)):.4%}")
    return losses


def validate(rows, configurations, seeds, test):
    runs = {key: {} for key in product(configurations, seeds)}
    expected = {p: stages(p, test) for p in configurations}
    starts, metadata = {}, {}
    for row in rows:
        seed, passes, batch = map(int, (row["seed"], row["passes"], row["batch"]))
        config = passes, batch
        key = config, seed
        if key not in runs:
            raise ValueError(f"unexpected run {key}")
        step, book = int(row["updates"]), int(row["book"])
        index = row["stage"], step, book
        total = passes * ROWS // batch
        phase = "Development" if step <= total//4 else "Consolidation" if step <= total//2 else "FineTuning"
        count = 5632 if row["stage"] == "validation" else 11264
        if (index not in expected[config] or index in runs[key]
                or (int(row["cells"]), int(row["k"]), row["scale"]) != GRAPH
                or row["strategy"] != STRATEGY or int(row["unique"]) != ROWS or row["phase"] != phase
                or int(row["train_targets"]) != step * 22 * batch or int(row["scored"]) != count
                or not 0 <= float(row["nll"]) < math.inf or not 0 <= int(row["hits"]) <= count
                or row["backend"] != "cuda" or int(row["model_bytes"]) <= 0
                or not 0 <= float(row["train_seconds"]) <= float(row["elapsed_seconds"]) < math.inf
                or int(row["peak_rss_kib"]) <= 0 or int(row["samples"]) < 1
                or int(row["sampled_peak_mib"]) <= 0 or len(bytes.fromhex(row["sha256"])) != 32):
            raise ValueError(f"invalid curve {key} {index}")
        meta = tuple(row[k] for k in ("elapsed_seconds", "peak_rss_kib", "samples", "sampled_peak_mib",
                                     "model_bytes", "sha256"))
        if metadata.setdefault(key, meta) != meta:
            raise ValueError("archive or resource metadata changed within a run")
        if step == 0 and starts.setdefault((seed, book), (row["nll"], row["hits"])) != (row["nll"], row["hits"]):
            raise ValueError("starting predictions differ across schedules")
        runs[key][index] = row
    for (config, seed), values in runs.items():
        if list(values) != expected[config]:
            raise ValueError(f"incomplete learning curve {config} {seed}")
        times = [float(r["train_seconds"]) for r in values.values()]
        if sorted(times) != times or times[0] != 0 or times[-1] <= 0:
            raise ValueError("invalid training time")
    return runs


def audit(directory, winner=None):
    configs, seeds, books, stage = plan(winner)
    runs = validate(read(directory / "results.tsv"), configs, seeds, bool(winner))
    refs = controls(directory, books, stage)
    losses = {}
    for config in configs:
        chosen = [runs[config, s] for s in seeds]
        checkpoints = steps(*config)
        n = checkpoints[-1]
        curve = [mean(float(run["validation", k, b]["nll"]) for run, b in product(chosen, lib.VALID))
                 for k in checkpoints]
        by_seed = [mean(float(run[stage, n, b]["nll"]) for b in books) for run in chosen]
        by_book = [mean(float(run[stage, n, b]["nll"]) for run in chosen) for b in books]
        seconds = mean(float(run[stage, n, books[0]]["train_seconds"]) for run in chosen)
        hits = sum(int(run[stage, n, b]["hits"]) for run, b in product(chosen, books))
        targets = sum(int(run[stage, n, b]["scored"]) for run, b in product(chosen, books))
        losses[config] = by_seed
        gain = curve[0] - curve[-1]
        print(config, "validation", lib.fmt(curve))
        print("train", f"{seconds:.2f}", "gain/100k", f"{gain * 1e5/(GOALS*config[0]):.6f}",
              "gain/min", f"{gain * 60/seconds:.6f}")
        print(stage, "mean", mean(by_seed), "starts", lib.fmt(by_seed), "books", lib.fmt(by_book),
              "hits", hits, f"{hits/targets:.4%}")
        if winner:
            print("no-write", mean(float(r["no-write", n, b]["nll"]) for r, b in product(chosen, books)))
    last = [list(r.values())[-1] for r in runs.values()]
    print("seconds", sum(float(r["elapsed_seconds"]) for r in last),
          "train", sum(float(r["train_seconds"]) for r in last),
          "peak KiB", max(int(r["peak_rss_kib"]) for r in last),
          "sampled MiB", max(int(r["sampled_peak_mib"]) for r in last))
    if not winner:
        choice = min(configs, key=lambda a: (mean(losses[a]), a))
        print("selected", choice)
        return choice
    for other in (BASE, 2, 3, 4):
        values = losses[other] if other == BASE else [refs[other]] * len(seeds)
        print("vs", other, mean(values)-mean(losses[winner]), "confirmed", confirmed(values, losses[winner]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--books", type=Path, default=Path("../../Messungen/token-text/gutenberg-expanded"))
    parser.add_argument("--confirm", type=Path, help="directory with all validation runs")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--export-dir", type=Path, help="new directory for the trained models and curves")
    parser.add_argument("--binary", type=Path, help="reuse the archived executable from selection")
    args = parser.parse_args()
    if args.binary and (not args.confirm or args.report):
        parser.error("--binary requires --confirm without --report")
    winner = audit(args.confirm) if args.confirm else None
    if args.report:
        audit(args.report, winner)
        return
    verify_files(args.books, bool(winner))
    if args.binary:
        expected = (args.confirm / "engine.sha256").read_text().strip()
        if hashlib.sha256(args.binary.read_bytes()).hexdigest() != expected:
            parser.error("executable differs from the selection run")
    else:
        subprocess.run(["cargo", "build", "--release", "--locked", "--example", "neural_signal",
                        "--features", "cuda,checkpoint"], check=True)
    directory = args.export_dir.resolve() if args.export_dir else Path(tempfile.mkdtemp(prefix="nerva-passes-"))
    if args.export_dir:
        directory.mkdir()
    print(directory, flush=True)
    binary = directory / "neural_signal"
    shutil.copy(args.binary or "target/release/examples/neural_signal", binary)
    (directory / "engine.sha256").write_text(hashlib.sha256(binary.read_bytes()).hexdigest() + "\n")
    configs, seeds, books, stage = plan(winner)
    with (directory / "frequencies.tsv").open("x") as f:
        subprocess.run([binary, "--library", "--passes", "1", "4", "--frequencies", STRATEGY,
                        stage, args.books], stdout=f, check=True)
    controls(directory, books, stage)
    rows = []
    for seed, (passes, batch) in product(seeds, configs):
        path = directory / f"interleaved-{seed}-p{passes}-b{batch}.tsv"
        archive = path.with_suffix(".nvt")
        command = [binary, "--library", "--passes", str(passes), str(batch), "--cuda-reuse",
                   "0", "128", "16", str(seed), *map(str, GRAPH), STRATEGY, stage, args.books, archive]
        rec = [dict(passes=passes, batch=batch, **r) for r in lib.measure(command, path, archive)]
        validate(rec, [(passes, batch)], [seed], bool(winner))
        write(path.with_suffix(".meta"), rec)
        rows.extend(rec)
    write(directory / "results.tsv", rows)
    audit(directory, winner)


if __name__ == "__main__":
    main()
