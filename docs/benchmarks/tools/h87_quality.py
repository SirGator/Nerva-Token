"""Fit the H86 Fast readout at large widths and audit held-out generation."""

import argparse
import csv
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

from h85_report import SEEDS, TARGETS
from h85_transfer import STORIES

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT.parents[1] / "target/release/examples/context_generation"
WIDTHS = (256, 1000, 10000)
PILOT = SEEDS[:3]
HEADER = "seed neurons input_width embedding_scale features story season animal generated".split()
FOLDS = tuple(product(range(2), range(3)))


def ridge(x, y, penalty, dual):
    """Solve in feature or sample space, using one triangle of the Gram matrix."""
    from scipy.linalg import cho_factor, cho_solve
    from scipy.linalg.blas import dsyrk

    gram = dsyrk(1., x.T, trans=int(dual))
    gram.ravel(order="F")[::len(gram) + 1] += penalty
    factor = cho_factor(gram, overwrite_a=True, check_finite=False)
    if dual:
        return x.T @ cho_solve(factor, y, check_finite=False)
    return cho_solve(factor, x.T @ y, check_finite=False)


def columns(width):
    m = width // 4
    result = []
    start = 0
    for size, keep in zip((m + 1, m, m - 1, m), (65, 64, 63, 64)):
        result.extend(start + (2 * i + 1) * size // (2 * keep) for i in range(keep))
        start += size
    return result


def fit(directory, width, restricted=False):
    import numpy as np

    # There is one record per training response, before any replication.
    dtype = np.dtype([("season", "<u4"), ("animal", "<u4"), ("next", "<u4"),
                      ("row", "<f4", (width,))])
    data = np.fromfile(directory / "train.bin", dtype=dtype)
    if (len(data) != 4074 or np.any(data["season"] >= 2) or np.any(data["animal"] >= 3)
            or np.any(data["next"] >= 36) or not np.isfinite(data["row"]).all()):
        raise ValueError("invalid H87 training export")
    responses = data["row"]
    if restricted:
        indices = np.array(columns(width), dtype="<u4")
        indices.tofile(directory / "columns.bin")
        responses = responses[:, indices]
    for season, animal in FOLDS:
        # Match Fit::Reweighted exactly, including its feature standardization.
        sw = data["season"] == season
        aw = data["animal"] == animal
        w = np.where(sw, np.where(aw, 0., 3.), np.where(aw, 4., 1.))
        keep = w > 0
        w = w[keep]
        n = w.sum()
        if len(w) != 3395 or n != 8148:
            raise ValueError("invalid held-out training fold")
        x = np.ascontiguousarray(responses[keep], dtype=np.float64)
        y = np.eye(36)[data["next"][keep]]
        mean = (w @ x) / n
        bias = (w @ y) / n
        x -= mean
        variance = np.einsum("ij,ij,i->j", x, x, w) / n
        scale = np.divide(1., np.sqrt(variance), out=np.zeros_like(mean), where=variance > 0)
        x *= scale
        x *= np.sqrt(w)[:, None]
        y = (y - bias) * np.sqrt(w)[:, None]
        penalty = n * 1e-5
        weights = ridge(x, y, penalty, dual=x.shape[1] > len(w))
        if width == 256 and (season, animal) == (0, 0):
            dual = ridge(x, y, penalty, dual=True)
            error = np.max(np.abs(x @ (dual - weights)))
            if not np.isfinite(error) or error >= 1e-7:
                raise ValueError(f"primal/dual disagreement: {error}")
            print(f"max weighted training score difference {error:.3g}", file=sys.stderr)
        with (directory / f"head-{season}-{animal}.bin").open("wb") as stream:
            for block in (mean, scale, bias, weights):
                block.astype("<f8", copy=False).tofile(stream)
        del x


PRIMARY = tuple((w, s, w) for w, s in product(WIDTHS, PILOT))
EXTRA = (tuple((1000, s, 1000) for s in SEEDS[3:])
         + tuple((w, s, 256) for w, s in product(WIDTHS[1:], PILOT)))


def measure(item):
    (width, seed), features = item
    blocks = {}
    with tempfile.TemporaryDirectory(prefix="nerva-h87-") as directory:
        command = [BINARY, str(seed), "--quality", str(width)]
        subprocess.run([*command, "collect", directory], check=True)
        for size in features:
            fit(Path(directory), width, restricted=size != width)
            mode = "generate" if size == width else "restricted"
            block = subprocess.check_output([*command, mode, directory], encoding="utf-8")
            header, *rows = block.splitlines()
            if header.split("\t") != HEADER:
                raise ValueError(f"unexpected generator header {header}")
            blocks[width, seed, size] = rows
    return blocks


def reproduce(jobs, files):
    # Reuse the same training responses for both readout sizes.
    tasks = {}
    for path, groups in files:
        if path.exists():
            raise FileExistsError(path)
        for width, seed, size in groups:
            tasks.setdefault((width, seed), []).append(size)
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        blocks = {k: v for batch in pool.map(measure, tasks.items()) for k, v in batch.items()}
    for path, groups in files:
        with path.open("x", encoding="utf-8") as out:
            print(*HEADER, sep="\t", file=out)
            for key in groups:
                print(*blocks[key], sep="\n", file=out)


def score(counts, group, case, generated):
    tokens = tuple(generated.split())
    if len(tokens) != 7 or " ".join(tokens) != generated:
        raise ValueError(f"invalid continuation {group} {case}")
    target = TARGETS[case]
    hits = counts.setdefault(group, [0, 0, 0])
    hits[0] += tokens[0] == target[0]
    hits[1] += tokens[4] == target[4]
    hits[2] += tokens == target


def read(files):
    counts, reference = {}, {}
    with (ROOT / "h86.tsv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if (row["neurons"] == "256" and row["stories"] == "48" and row["arm"] == "Fast"
                    and row["filler"] == "Balanced" and row["fit"] == "Reweighted"):
                seed, story = int(row["seed"]), int(row["story"])
                case = (row["season"], row["animal"])
                key = (seed, story, case)
                if key in reference:
                    raise ValueError(f"duplicate H86 reference {key}")
                reference[key] = row["generated"]
                if seed not in PILOT:
                    score(counts, (256, seed, 256), case, row["generated"])
    if reference.keys() != set(product(SEEDS, STORIES, TARGETS)):
        raise ValueError("incomplete H86 comparison")
    for path, groups in files:
        expected = set(product(groups, STORIES, TARGETS))
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
            if next(reader, None) != HEADER:
                raise ValueError(f"{path}: wrong header")
            for row in reader:
                seed, width, inputs, scale, features, story, season, animal, generated = row
                width, seed, story = int(width), int(seed), int(story)
                case, group = (season, animal), (width, seed, int(features))
                key = (group, story, case)
                if key not in expected:
                    raise ValueError(f"unknown or duplicate H87 case {key}")
                expected.remove(key)
                if int(inputs) != width // 4 + 1 or float(scale) != 0.9:
                    raise ValueError(f"unexpected input dimensions or scale {key}")
                if width == 256 and reference[seed, story, case] != generated:
                    raise ValueError(f"continuation differs from H86 {key}")
                score(counts, group, case, generated)
        if expected:
            raise ValueError(f"incomplete cases in {path}")
    return counts


def report(counts, controls):
    print("study\tneurons\tfeatures\tseed\tn\tanimal_pct\tseason_pct\texact_pct\tvs_256_pp")
    studies = [("pilot", w, w, PILOT) for w in WIDTHS]
    if controls:
        studies.extend(("ten", w, w, SEEDS) for w in WIDTHS[:2])
        studies.extend(("restricted", w, 256, PILOT) for w in WIDTHS[1:])
    for name, width, features, group in studies:
        for seed in (*group, "pooled"):
            seeds = group if seed == "pooled" else [seed]
            n = len(STORIES) * len(TARGETS) * len(seeds)
            hits = [sum(counts[width, s, features][i] for s in seeds) for i in range(3)]
            change = hits[2] - sum(counts[256, s, 256][2] for s in seeds)
            print(name, width, features, seed, n,
                  *(f"{100 * v / n:.3f}" for v in [*hits, change]), sep="\t")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--controls", type=Path, help="additional seeds and 256-output controls")
    parser.add_argument("--reproduce", action="store_true", help="generate new TSVs before auditing")
    parser.add_argument("--jobs", type=int, default=1, choices=range(1, 4))
    args = parser.parse_args()
    files = [(args.data, PRIMARY)]
    if args.controls:
        if args.data.resolve() == args.controls.resolve():
            parser.error("data and controls must be separate files")
        files.append((args.controls, EXTRA))
    if args.reproduce:
        reproduce(args.jobs, files)
    report(read(files), bool(args.controls))


if __name__ == "__main__":
    main()
