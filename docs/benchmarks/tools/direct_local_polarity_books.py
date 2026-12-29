"""Cross sources with a shared signed growth schedule before joint book training."""
from concurrent.futures import ThreadPoolExecutor
from ctypes import c_float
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
from direct_local_books import STEPS, decode
from direct_passes import GRAPH, STRATEGY, controls
from direct_local_pairing import execute
from direct_data import read
from direct_stories import write

ROOT = lib.ROOT / "direct-local-polarity-books"
TEST = (1497, 3207, 1232, 5827)
SEEDS = range(16418, 16426)
CROSS = ("both", "excitatory", "inhibitory", "neither")
ARMS = CROSS + ("late", "zero", "fixed")


def verify_files(directory, test):
    lib.verify_files(directory, False)
    if test:
        lines = (lib.ROOT / "direct-local-polarity-books.sha256").read_text().splitlines()
        if [line.split()[1] for line in lines] != [f"pg{i}.raw" for i in TEST]:
            raise ValueError("unexpected held books")
        for line in lines:
            digest, name = line.split()
            if hashlib.sha256((directory / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"source mismatch for {name}")


def pack(path, records):
    with path.open("xb") as file, gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0) as data:
        with io.TextIOWrapper(data) as f:
            writer = None
            for row in records:
                if writer is None:
                    writer = csv.DictWriter(f, row.keys(), delimiter="\t", lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)


def prepare(directory, books, jobs, *, routing=(), seeds=SEEDS):
    verify_files(books, False)
    subprocess.run(["cargo", "build", "--release", "--locked", "--example", "neural_signal",
                    "--features", "cuda,checkpoint"], check=True)
    directory.mkdir()
    binary = directory / "neural_signal"
    shutil.copy("target/release/examples/neural_signal", binary)
    (directory / "engine.sha256").write_text(hashlib.sha256(binary.read_bytes()).hexdigest() + "\n")

    def develop(seed):
        rows, meta = execute([binary, "--library", "--plan-sources", *routing, seed, books, directory])
        [row] = csv.DictReader(rows.splitlines(), delimiter="\t")
        digest = hashlib.sha256((directory / f"{seed}.growth").read_bytes()).hexdigest()
        print(seed, row["edges"], meta["seconds"], flush=True)
        return dict(**row, elapsed_seconds=meta["seconds"], cpu_seconds=meta["cpu_seconds"],
                    peak_rss_kib=meta["peak_rss_kib"], sha256=digest)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        write(directory / "formation.tsv", list(pool.map(develop, seeds)))
    pack(directory / "growth.tsv.gz", (dict(seed=s, **r) for s in seeds for r in read(directory / f"{s}.growth")))


def collect(directory, books, *, routing=()):
    verify_files(books, True)
    binary = directory / "neural_signal"
    if hashlib.sha256(binary.read_bytes()).hexdigest() != (directory / "engine.sha256").read_text().strip():
        raise ValueError("executable changed")
    for s, row in zip(SEEDS, read(directory / "formation.tsv"), strict=True):
        if int(row["seed"]) != s or hashlib.sha256((directory / f"{s}.growth").read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("local schedule changed")
    def command(arm):
        return [binary, "--library", "--cross", arm, *routing, "--passes", "1", "16"]
    with (directory / "frequencies.tsv").open("x") as f:
        subprocess.run([*command("fixed"), "--frequencies", STRATEGY, "test", books], stdout=f, check=True)
    controls(directory, TEST, "test")
    rows = []
    for i, seed in enumerate(SEEDS):
        order = ARMS[i % len(ARMS):] + ARMS[:i % len(ARMS)]
        for arm in order:
            path = directory / f"{seed}-{arm}.tsv"
            archive = path.with_suffix(".nvt")
            cmd = [*command(arm), "--cuda-reuse", "0", "128", "16", str(seed),
                   *map(str, GRAPH), STRATEGY, "test", books, archive]
            rec = lib.measure(cmd, path, archive)
            write(path.with_suffix(".meta"), rec)
            rows.extend(rec)
    write(directory / "results.tsv", rows)
    pack(directory / "channels.tsv.gz", (dict(seed=s, arm=a, **r) for s,a in product(SEEDS, ARMS)
                                         for r in read(directory / f"{s}-{a}.channels")))


def growth(directory, seeds):
    history, counts = {}, {}
    digests = {s: hashlib.sha256(b"receiver\toffset\tcontacts\n") for s in seeds}
    for s, r in zip(seeds, read(directory / "formation.tsv"), strict=True):
        if (s != int(r["seed"]) or int(r["local_steps"]) != 80 or int(r["targets"]) != 28160
                or not 0 < float(r["seconds"]) <= float(r["elapsed_seconds"]) < math.inf
                or not 0 < float(r["cpu_seconds"]) < math.inf or int(r["peak_rss_kib"]) <= 0):
            raise ValueError(f"invalid source formation on {s}")
        counts[s] = r
    with gzip.open(directory / "growth.tsv.gz", "rt") as f:
        for record in csv.DictReader(f, delimiter="\t"):
            key = s, j = int(record["seed"]), int(record["receiver"])
            if key in history or s not in seeds or j not in range(135, 270):
                raise ValueError(f"unexpected receiver {key}")
            digests[s].update(f"{j}\t{record['offset']}\t{record['contacts']}\n".encode())
            history[key] = decode(record)[1]
    if set(history) != set(product(seeds, range(135, 270))):
        raise ValueError("missing growth history")
    for s in seeds:
        count = sum(len(history[s, j]) for j in range(135, 270))
        if int(counts[s]["edges"]) != 21200 + count or digests[s].hexdigest() != counts[s]["sha256"]:
            raise ValueError("inconsistent formation archive")
    return history, counts


def parse_contacts(row):
    slots, sources = {}, set()
    for c in row["contacts"].split(",") if row["contacts"] else []:
        sid, src, weight = c.split(":")
        k, x, w = int(sid), int(src), float(weight)
        if (k in slots or x in sources or x not in range(270, 526)
                or (not 0 < w <= .5 if row["arm"] == "fixed" else w != 0)):
            raise ValueError("bad contact identity or starting weight")
        slots[k] = x
        sources.add(x)
    return slots


def check_channels(rowset, seeds, history):
    channels, ndry = {}, [0, 0]
    for r in rowset:
        key = int(r["seed"]), int(r["receiver"]), r["arm"]
        if key in channels:
            raise ValueError("repeated receiver condition")
        channels[key] = parse_contacts(r)
    if set(channels) != set(product(seeds, range(135, 270), ARMS)):
        raise ValueError("incomplete trial wiring")
    for s in seeds:
        old = set()
        for j in range(135, 270):
            fixed = channels[s, j, "fixed"]
            if not fixed == channels[s, j, "late"] == channels[s, j, "zero"]:
                raise ValueError("different initial graph")
            old.update(fixed)
            start = 32001+(j-135)*80
            expected = {start+i: x for i, (_, x, _, _) in enumerate(history[s, j])}
            if channels[s, j, "both"] != expected or any(channels[s, j, a].keys() != expected.keys() for a in CROSS):
                raise ValueError("formation differs from original")
            for slot, x in expected.items():
                other = channels[s, j, "neither"][slot]
                inh = (x - 270) % 5 == 4
                if inh != ((other - 270) % 5 == 4):
                    raise ValueError("changed polarity")
                if (channels[s, j, "excitatory"][slot] != (other if inh else x)
                        or channels[s, j, "inhibitory"][slot] != (x if inh else other)):
                    raise ValueError("changed source besides the intended polarity")
                ndry[int(inh)] += x != other
        if old != set(range(21201, 32001)) or sum(len(channels[s, j, "fixed"]) for j in range(135, 270)) != 10800:
            raise ValueError("incomplete baseline projection")
    return ndry


def uniform_validation_nll():
    """The validation kernel accumulates the 5632 losses serially in float32."""
    loss = c_float(math.log(135)).value
    total = 0.
    for _ in range(5632):
        total = c_float(total + loss).value
    return c_float(total / 5632).value


def validate(rows, seeds, formation, *, projections=None, held=TEST):
    uniform = uniform_validation_nll()
    expected = [("validation", k, b) for k, b in product(STEPS, lib.VALID)]
    expected.extend((a, 1024, b) for a, b in product(("test", "no-write"), held))
    tasks = product(seeds, ARMS) if projections is None else projections.keys()
    curves = {k: {} for k in tasks}
    metadata = {}
    starts = {}
    for r in rows:
        key = s, a = int(r["seed"]), r["arm"]
        idx = stage, k, b = r["stage"], int(r["updates"]), int(r["book"])
        phase = "Development" if k <= 256 else "Consolidation" if k <= 512 else "FineTuning"
        local = projections is not None or a in CROSS
        edges = (projections.get(key) if projections is not None
                 else int(formation[s]["edges"]) if key in curves and a in CROSS else 32000)
        skip = 80 if a == "late" else 0
        count = 5632 if stage == "validation" else 11264
        if (key not in curves or idx not in expected or idx in curves[key] or r["phase"] != phase
                or (int(r["cells"]), int(r["k"]), r["scale"]) != GRAPH or r["strategy"] != STRATEGY
                or int(r["unique"]) != 16384 or int(r["train_targets"]) != (k - skip)*352
                or int(r["local_steps"]) != (80 if local else 0) or float(r["growth_seconds"]) != 0
                or int(r["edges"]) != edges
                or int(r["scored"]) != count or not 0 <= int(r["hits"]) <= count or not 0 <= float(r["nll"]) < math.inf
                or not 0 <= float(r["train_seconds"]) <= float(r["elapsed_seconds"]) < math.inf
                or int(r["samples"]) < 1 or int(r["peak_rss_kib"]) <= 0 or int(r["sampled_peak_mib"]) <= 0
                or r["backend"] != "cuda" or int(r["model_bytes"]) <= 0 or len(bytes.fromhex(r["sha256"])) != 32):
            raise ValueError(f"bad measurement {key} {idx}")
        if k == 80 and (local or a == "late"):
            initial = r["nll"], r["hits"]
            if (float(r["train_seconds"]) != 0 or abs(float(r["nll"]) - uniform) > .000001
                    or initial != starts.setdefault((s, b), initial)):
                raise ValueError("unmatched cold prediction")
        meta = tuple(r[k] for k in ("elapsed_seconds", "peak_rss_kib", "samples", "sampled_peak_mib", "model_bytes", "sha256"))
        if metadata.setdefault(key, meta) != meta:
            raise ValueError("inconsistent archive metadata")
        curves[key][idx] = r
    for key, curve in curves.items():
        times = [float(r["train_seconds"]) for r in curve.values()]
        if list(curve) != expected or times != sorted(times) or not times or times[-1] <= 0:
            raise ValueError(f"incomplete curve {key}")
        for k in STEPS:
            if len({r["train_seconds"] for idx, r in curve.items() if idx[1] == k}) != 1:
                raise ValueError("changing training time between observations")
    return curves


def effects(v):
    x, e, i, r = (v[a] for a in CROSS)
    return {"E": (r-e+i-x)/2, "I": (r-i+e-x)/2, "joint": e+i-r-x,
            "init": v["fixed"]-v["zero"], "early": v["late"]-v["zero"], "plan": v["late"]-r,
            **{f"vs-{a}": v[a] - x for a in ("neither", "fixed", "zero")}}


def audit(directory):
    if len(bytes.fromhex((directory / "engine.sha256").read_text())) != 32:
        raise ValueError("missing binary hash")
    history, formation = growth(directory, SEEDS)
    with gzip.open(directory / "channels.tsv.gz", "rt") as f:
        print("changed sources E and I", check_channels(csv.DictReader(f, delimiter="\t"), SEEDS, history))
    curves = validate(read(directory / "results.tsv"), SEEDS, formation)
    controls(directory, TEST, "test")
    v = {}
    for a in ARMS:
        def curve(s, b, step=1024, stage="test"):
            return curves[s, a][stage, step, b]
        dev = [mean(float(curve(s, b, k, "validation")["nll"]) for s,b in product(SEEDS, lib.VALID)) for k in STEPS]
        pairs = list(product(SEEDS, TEST))
        v[a] = {(s,b): float(curve(s,b)["nll"]) for s,b in pairs}
        hits = sum(int(curve(s,b)["hits"]) for s,b in pairs)
        scores = sum(int(curve(s,b)["scored"]) for s,b in pairs)
        no_write = mean(float(curve(s,b,stage="no-write")["nll"]) for s,b in pairs)
        elapsed = mean(float(curve(s, TEST[0])["elapsed_seconds"]) for s in SEEDS)
        training = mean(float(curve(s, TEST[0])["train_seconds"]) for s in SEEDS)
        print(a, lib.fmt(dev), "held", mean(v[a].values()), hits, f"{hits/scores:.4%}",
              "no-write", no_write, "joint seconds", training, "elapsed", elapsed)
    per = {k:effects({a:t[k] for a,t in v.items()}) for k in product(SEEDS, TEST)}
    for effect in next(iter(per.values())):
        by_seed = [mean(per[s,b][effect] for b in TEST) for s in SEEDS]
        by_book = [mean(per[s,b][effect] for s in SEEDS) for b in TEST]
        threshold = .02 if effect.startswith("vs-") else .005
        passed = mean(by_seed)>=threshold and sum(d>0 for d in by_seed)>=6 and sum(d>0 for d in by_book)>=3
        print(effect, mean(by_seed), "graph", lib.fmt(by_seed), "book", lib.fmt(by_book), "passes", passed)
    last = [list(r.values())[-1] for r in curves.values()]
    print("seconds formation", sum(float(r["elapsed_seconds"]) for r in formation.values()),
          "training processes", sum(float(r["elapsed_seconds"]) for r in last),
          "RSS KiB", max(int(r["peak_rss_kib"]) for r in [*last, *formation.values()]),
          "observed MiB", max(int(r["sampled_peak_mib"]) for r in last))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--books", type=Path, default=Path("../../Messungen/token-text/gutenberg-expanded"))
    parser.add_argument("--jobs", type=int, default=4)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--export-dir", type=Path)
    group.add_argument("--report", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.export_dir:
        prepare(args.export_dir.resolve(), args.books, args.jobs)
        collect(args.export_dir.resolve(), args.books)
    audit(args.export_dir or args.report)
