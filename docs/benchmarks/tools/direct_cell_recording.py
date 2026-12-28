"""Record frozen whole-graph activity for the location/assignment diagnostic."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import argparse
import hashlib
import shutil
import subprocess
import tempfile

import numpy as np

from direct_assignment import SEEDS
from direct_data import read
from direct_stories import measure, write

ROOT = Path(__file__).resolve().parents[1]
TEST = ROOT / "direct-binding-blocks-test"
KEYS = tuple(product(SEEDS, ("mixed", "gate27")))
STAGES = ("test", "no-write")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def archives():
    ids = {(int(r["seed"]), r["arm"]): r["sha256"]
           for r in read(TEST / "results.tsv") if r["stage"] == "test"}
    if ids.keys() != set(KEYS) or len(set(ids.values())) != len(KEYS):
        raise ValueError("the six assignment graphs are required")
    return ids


def verify_predictions(path, key):
    old = [r for r in read(TEST / "free.tsv") if (int(r["seed"]), r["arm"]) == key]
    return compare(key, old, read(path), STAGES)


def compare(key, old, rows, stages):
    if len(old) != 192 or len(rows) != 192:
        raise ValueError("incomplete prediction table")
    labels, choices = [], []
    names = {}
    for i, (r, ref) in enumerate(zip(rows, old)):
        k = stages[i//96], str(i % 96)
        if ((ref["stage"], ref["row"]) != k or (r["stage"], r["row"]) != k
                or r["target"] != ref["target"].split()[0]
                or r["prediction"] != ref["continuation"].split()[0]):
            raise ValueError(f"{key} row {i} does not reproduce the archived decision")
        for field in ("target", "prediction"):
            n = int(r[field + "_id"])
            if not 0 <= n < 109 or names.setdefault(n, r[field]) != r[field]:
                raise ValueError("inconsistent word assignment")
        labels.append(int(r["target_id"]))
        choices.append(int(r["prediction_id"]))
    y = np.array(labels).reshape(2, 12, 2, 4)
    if (len(set(names.values())) != len(names)
            or np.any(y[0] != y[1]) or np.any(y[:, :, 0] != y[:, :, 1])
            or np.any(y[..., 0] != y[..., 3]) or np.any(y[..., 1] != y[..., 2])
            or np.any(y[..., 0] == y[..., 1])):
        raise ValueError("the two verb diagonals must be the same in both orders")
    return y.reshape(2, 24, 4), np.array(choices).reshape(2, 24, 4)


def record(directory, models, jobs):
    graph_ids = archives()
    subprocess.run(["cargo", "build", "--release", "--locked", "--example", "neural_signal",
                    "--features", "checkpoint"], check=True)
    binary = directory / "neural_signal"
    shutil.copy("target/release/examples/neural_signal", binary)

    def evaluate(key):
        seed, arm = key
        graph = models / str(seed) / f"{arm}-interval.nvt"
        if sha(graph) != graph_ids[key]:
            raise ValueError(f"unrecognized graph {key}")
        path = directory / f"{seed}-{arm}.tsv"
        raw = path.with_suffix(".bin")
        seconds, peak = measure(binary, ["--binding-load", "--selectivity", graph, raw], path)
        verify_predictions(path, key)
        return dict(seed=seed, arm=arm, sha256=graph_ids[key], raw_sha256=sha(raw),
                    bytes=raw.stat().st_size, elapsed_seconds=f"{seconds:.6f}", peak_rss_kib=peak)

    with ThreadPoolExecutor(jobs) as pool:
        write(directory / "resources.tsv", list(pool.map(evaluate, KEYS)))


def load(path):
    """Output-edge targets are vocabulary indices. All other indices are graph rows."""
    with path.open("rb") as f:
        if f.read(8) != b"NVSEL01\n" or tuple(np.fromfile(f, "<u4", 3)) != (1000, 109, 5400):
            raise ValueError("expected the frozen 1,000-cell graph")
        temperature = np.fromfile(f, "<f4", 1)[0]
        roles = np.fromfile(f, "u1", 1000)
        ports = np.fromfile(f, "<u4", 109)
        bias, memory = np.fromfile(f, "<f4", 2*109).reshape(2, 109)
        src, dst = np.fromfile(f, "<u4", 2*5400).reshape(-1, 2).T
        dtype = np.dtype([("pre", "<f4", (9, 1000)), ("contributions", "<f4", (5400, 2)),
                          ("post", "<f4", (1000,))])
        raw = np.fromfile(f, dtype, 192).reshape(2, 24, 4)
        if f.read(1):
            raise ValueError("trailing bytes")
    states = np.concatenate((raw["pre"], raw["post"][..., None, :]), axis=-2)
    if (temperature != np.float32(.08)
            or tuple(np.bincount(roles)) != (109, 0, 626, 156, 109)
            or not np.array_equal(np.sort(ports), np.flatnonzero(roles == 4))
            or src.max() >= 1000 or dst.max() >= 109 or np.any(roles[src]//2 != 1)
            or not all(np.isfinite(a).all() for a in (states, raw["contributions"], bias, memory))
            or np.any(np.abs(states) > 1)
            or not np.array_equal(states[:, :, :2, :4], states[:, :, 2:, :4])
            or not np.array_equal(raw["contributions"][1, ..., 0], raw["contributions"][1, ..., 1])):
        raise ValueError("invalid cells, premature query effect or traces present in no-write")
    return dict(temperature=float(temperature), roles=roles, ports=ports, src=src, dst=dst,
                bias=bias.astype(float), memory=memory.astype(float)), states, raw["contributions"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("../../Messungen/NERVA-Token-Orte-14701"))
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    folder = args.output or Path(tempfile.mkdtemp(prefix="nv-recordings-"))
    if args.output:
        folder.mkdir()
    print(folder, flush=True)
    record(folder, args.models, args.jobs)
