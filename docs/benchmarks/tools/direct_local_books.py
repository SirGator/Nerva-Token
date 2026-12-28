"""One-pass comparison of signed local growth and the fixed prose graph."""
from itertools import product
from pathlib import Path
from statistics import mean
import argparse
import csv
import gzip
import hashlib
import io
import math
import shutil
import subprocess

import direct_library as lib
from direct_passes import GRAPH, STRATEGY, controls
from direct_data import read
from direct_stories import write

ROOT = lib.ROOT / "direct-local-books"
TEST = (135, 205, 2376, 2680)
STEPS = (80, 256, 512, 1024)
MATCH = {"local": "random", "structure": "random-reset"}
FIELDS = ("arm", "seed", "receiver", "offset", "contacts")


def plan(winner):
    if winner is None:
        return ("local", "random", "structure", "random-reset", "fixed"), range(16410, 16413), lib.VALID, "validation"
    return (winner, MATCH[winner], "fixed"), range(16413, 16418), TEST, "test"


def verify_files(directory, test):
    lib.verify_files(directory, False)
    if test:
        lines = (lib.ROOT / "direct-local-books.sha256").read_text().splitlines()
        if [line.split()[1] for line in lines] != [f"pg{i}.raw" for i in TEST]:
            raise ValueError("unexpected held books")
        for line in lines:
            digest, name = line.split()
            if hashlib.sha256((directory / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"source mismatch for {name}")


def collect(directory, source, confirm, winner):
    arms, seeds, books, stage = plan(winner)
    verify_files(source, bool(winner))
    if confirm:
        executable = confirm / "neural_signal"
        if hashlib.sha256(executable.read_bytes()).hexdigest() != (confirm / "engine.sha256").read_text().strip():
            raise ValueError("selection executable mismatch")
    else:
        subprocess.run(["cargo", "build", "--release", "--locked", "--example", "neural_signal",
                        "--features", "cuda,checkpoint"], check=True)
        executable = "target/release/examples/neural_signal"
    directory.mkdir()
    binary = directory / "neural_signal"
    shutil.copy(executable, binary)
    (directory / "engine.sha256").write_text(hashlib.sha256(binary.read_bytes()).hexdigest() + "\n")

    def command(arm):
        return [binary, "--library", "--paired", arm, "--passes", "1", "16"]

    with (directory / "frequencies.tsv").open("x") as f:
        subprocess.run([*command("fixed"), "--frequencies", STRATEGY, stage, source], stdout=f, check=True)
    controls(directory, books, stage)
    rows, contacts = [], []
    for seed, arm in product(seeds, arms):
        path = directory / f"{seed}-{arm}.tsv"
        archive = path.with_suffix(".nvt")
        cmd = [*command(arm), "--cuda-reuse", "0", "128", "16", str(seed),
               *map(str, GRAPH), STRATEGY, stage, source, archive]
        rec = lib.measure(cmd, path, archive)
        write(path.with_suffix(".meta"), rec)
        rows.extend(rec)
        if arm != "fixed":
            contacts.extend(dict(arm=arm, seed=seed, **c) for c in read(path.with_suffix(".contacts")))
    write(directory / "results.tsv", rows)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, FIELDS, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(contacts)
    (directory / "contacts.tsv.gz").write_bytes(gzip.compress(buf.getvalue().encode(), mtime=0))


def validate(rows, arms, seeds, test):
    runs = {k: {} for k in product(arms, seeds)}
    expected = [("validation", k, b) for k, b in product(STEPS, lib.VALID)]
    if test:
        expected.extend((s, STEPS[-1], b) for s, b in product(("test", "no-write"), TEST))
    metadata = {}
    for r in rows:
        key = arm, seed = r["arm"], int(r["seed"])
        idx = stage, k, book = r["stage"], int(r["updates"]), int(r["book"])
        phase = "Development" if k <= 256 else "Consolidation" if k <= 512 else "FineTuning"
        count = 5632 if stage == "validation" else 11264
        steps = 0 if arm == "fixed" else 80
        growth = float(r["growth_seconds"])
        n = int(r["edges"])
        if (key not in runs or idx not in expected or idx in runs[key]
                or (int(r["cells"]), int(r["k"]), r["scale"]) != GRAPH
                or r["phase"] != phase or r["strategy"] != STRATEGY or int(r["unique"]) != 16384
                or int(r["train_targets"]) != k * 16 * 22 or int(r["scored"]) != count
                or int(r["local_steps"]) != steps or (arm == "fixed" and n != 32000)
                or not 21200 <= n <= 32000 or (growth == 0) != (steps == 0)
                or not 0 <= growth <= float(r["train_seconds"]) <= float(r["elapsed_seconds"]) < math.inf
                or not 0 <= float(r["nll"]) < math.inf or not 0 <= int(r["hits"]) <= count
                or int(r["samples"]) < 1 or int(r["peak_rss_kib"]) <= 0 or int(r["sampled_peak_mib"]) <= 0
                or r["backend"] != "cuda" or int(r["model_bytes"]) <= 0 or len(bytes.fromhex(r["sha256"])) != 32):
            raise ValueError(f"unmatched measurement {key} {idx}")
        meta = tuple(r[k] for k in ("elapsed_seconds", "peak_rss_kib", "samples", "sampled_peak_mib",
                                    "model_bytes", "sha256", "growth_seconds", "edges"))
        if metadata.setdefault(key, meta) != meta:
            raise ValueError("archive or resource metadata changed")
        runs[key][idx] = r
    for key, curve in runs.items():
        times = [float(r["train_seconds"]) for r in curve.values()]
        if list(curve) != expected or times != sorted(times) or not times or times[0] <= 0:
            raise ValueError(f"incomplete curve {key}")
        for k in STEPS:
            if len({r["train_seconds"] for idx, r in curve.items() if idx[1] == k}) != 1:
                raise ValueError("changing training time between observations")
    return runs


def decode(row):
    seen = set()
    parsed = []
    previous = 0
    if not -.5 <= float(row["offset"]) <= .5:
        raise ValueError("cell offset outside local bounds")
    if row["contacts"]:
        for record in row["contacts"].split(","):
            time, source, sign, weight = record.split(":")
            t, i, w = int(time), int(source), float(weight)
            if (not previous < t <= 80 or not 270 <= i < 526 or i in seen or not 0 <= w <= .5
                    or sign != ("I" if (i - 270) % 5 == 4 else "E")):
                raise ValueError("invalid source, sign, timing or weight")
            previous = t
            seen.add(i)
            parsed.append((t, i, sign, w))
    return float(row["offset"]), parsed


def compare_contacts(rows, runs):
    nets = {k: {} for k in runs if k[0] != "fixed"}
    for r in rows:
        k = r["arm"], int(r["seed"])
        i = int(r["receiver"])
        if k not in nets or i in nets[k] or not 135 <= i < 270:
            raise ValueError("invalid receiver or duplicate contact list")
        nets[k][i] = decode(r)
    if any(sorted(ports) != list(range(135, 270)) for ports in nets.values()):
        raise ValueError("missing output cells")
    counts = {}
    for (arm, seed), ports in nets.items():
        if arm in MATCH:
            if (MATCH[arm], seed) not in nets:
                raise ValueError("missing matching control")
            control = nets[MATCH[arm], seed]
            for i, (_, edges) in ports.items():
                if [(t, p) for t, _, p, _ in edges] != [(t, p) for t, _, p, _ in control[i][1]]:
                    raise ValueError("formation time or polarity differs")
        if arm in ("structure", "random-reset"):
            peer = ("local" if arm == "structure" else "random", seed)
            if peer in nets and ports != nets[peer]:
                raise ValueError("different pre-reset state")
        degrees = [len(edges) for _, edges in ports.values()]
        flat = [c for _, edges in ports.values() for c in edges]
        if len(flat) + 21200 != int(next(iter(runs[arm, seed].values()))["edges"]):
            raise ValueError("contact count differs from graph")
        counts[arm, seed] = (len(flat), min(degrees), max(degrees),
                             sum(p == "I" for _, _, p, _ in flat),
                             sum(w != 0 for _, _, _, w in flat))
    return counts


def decision(by_seed, by_book):
    return mean(by_seed) >= .02 and sum(x > 0 for x in by_seed) >= 4 and sum(x > 0 for x in by_book) >= 3


def audit(directory, winner=None):
    arms, seeds, books, stage = plan(winner)
    if len(bytes.fromhex((directory / "engine.sha256").read_text())) != 32:
        raise ValueError("missing executable digest")
    runs = validate(read(directory / "results.tsv"), arms, seeds, bool(winner))
    with gzip.open(directory / "contacts.tsv.gz", "rt") as f:
        counts = compare_contacts(csv.DictReader(f, delimiter="\t"), runs)
    refs = controls(directory, books, stage)
    losses = {}
    for arm in arms:
        def curve(s, b, step=1024, which=stage):
            return runs[arm, s][which, step, b]
        dev = [mean(float(curve(s, b, k, "validation")["nll"]) for s, b in product(seeds, lib.VALID))
               for k in STEPS]
        pairs = list(product(seeds, books))
        losses[arm] = {(s, b): float(curve(s, b)["nll"]) for s, b in pairs}
        hits = sum(int(curve(s, b)["hits"]) for s, b in pairs)
        targets = sum(int(curve(s, b)["scored"]) for s, b in pairs)
        seconds, growth, elapsed = [mean(float(curve(s, books[0])[x]) for s in seeds)
                                    for x in ("train_seconds", "growth_seconds", "elapsed_seconds")]
        print(arm, "validation", lib.fmt(dev), "train, growth, elapsed", lib.fmt((seconds, growth, elapsed)))
        if arm != "fixed":
            print("edges, min, max, inhibitory, active before reset", [counts[arm, s] for s in seeds])
        print(stage, "mean", mean(losses[arm].values()), "hits", hits, f"{hits/targets:.4%}")
        if winner:
            print("no-write", mean(float(curve(s, b, which="no-write")["nll"]) for s, b in pairs))
            print("by book", lib.fmt(mean(losses[arm][s, b] for s in seeds) for b in books))
    last = [list(r.values())[-1] for r in runs.values()]
    print("seconds", sum(float(r["elapsed_seconds"]) for r in last),
          "RSS KiB", max(int(r["peak_rss_kib"]) for r in last),
          "observed MiB", max(int(r["sampled_peak_mib"]) for r in last))
    if not winner:
        selected = min(MATCH, key=lambda a: mean(losses[a].values()))
        print("selected", selected)
        return selected
    for other in (MATCH[winner], "fixed"):
        diff = {pair: v - losses[winner][pair] for pair, v in losses[other].items()}
        by_seed = [mean(diff[s, b] for b in books) for s in seeds]
        by_book = [mean(diff[s, b] for s in seeds) for b in books]
        print(other, "minus", winner, mean(by_seed), "graph", lib.fmt(by_seed), "book", lib.fmt(by_book),
              "criterion", decision(by_seed, by_book))
    print("order 4 minus selected", refs[4] - mean(losses[winner].values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--books", type=Path, default=Path("../../Messungen/token-text/gutenberg-expanded"))
    parser.add_argument("--confirm", type=Path, help="directory with the complete selection runs")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--export-dir", type=Path, help="new directory for the trained models and curves")
    group.add_argument("--report", type=Path)
    args = parser.parse_args()
    winner = audit(args.confirm) if args.confirm else None
    if args.export_dir:
        collect(args.export_dir.resolve(), args.books, args.confirm, winner)
        return audit(args.export_dir, winner)
    if args.report:
        if args.confirm and (args.report / "engine.sha256").read_bytes() != (args.confirm / "engine.sha256").read_bytes():
            raise ValueError("study versions differ")
        return audit(args.report, winner)
    if args.confirm:
        parser.error("specify confirmation data via --report or --export-dir")
    selection, held = ROOT / "selection", ROOT / "confirmation"
    if (selection / "engine.sha256").read_bytes() != (held / "engine.sha256").read_bytes():
        raise ValueError("study versions differ")
    return audit(held, audit(selection))


if __name__ == "__main__":
    main()
