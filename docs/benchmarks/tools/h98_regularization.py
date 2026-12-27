"""Fit three stronger native H98 heads and diagnose a single update on validation only."""
import argparse
import csv
import math
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h97_head as h97
from h98_heads import save

PENALTIES = ("1e-8", "1e-7", "1e-6", "1e-5")
WARMSTART = h97.BINARY.with_name("fast_warmstart")
HEADER = ("seed penalty steps nfev fit_nll head_frobenius verbs paired initial_nll updated_features_nll "
          "joint_update_nll feature_rms").split()


def head_norm(path):
    import numpy as np
    # TSV rows contain 250 feature weights and a final bias. Restore the
    # exact FP32 values before summing squared weights in FP64.
    packed = np.loadtxt(path, dtype="<f4", delimiter="\t")
    if packed.shape != (135, 251) or not np.isfinite(packed).all():
        raise ValueError(f"{path}: invalid head")
    return np.linalg.norm(packed[:, :-1].astype(float))


def fit_seed(seed, out, work, penalties):
    import numpy as np

    if (work / "test.bin").exists():
        raise ValueError("unexpected test data")
    x, y = h97.data(work, "train", 256)
    verbs = np.unique(y[18::22])
    results = []
    for penalty in penalties:
        directory = out / f"penalty-{penalty}"
        directory.mkdir(exist_ok=True)
        meta = {}
        native, stats = h97.solve(x, y, "All", diagnostics=meta, l2=float(penalty))
        file = directory / f"{seed}-all.tsv"
        save(file, native)
        score, = h97.score(seed, "fast", work, "All", native, stats, verbs, validation_only=True)
        validation = dict(zip(h97.HEADER, score, strict=True))
        command = [WARMSTART, str(seed), "all", directory, "--first-update"]
        lines = subprocess.check_output(command, text=True).splitlines()
        update, = csv.DictReader(lines, delimiter="\t")
        if (update["seed"] != str(seed) or update["arm"] != "all"
                or not math.isclose(float(update["initial_nll"]), validation["nll"], abs_tol=1e-8)):
            raise ValueError(f"{seed}: warm start does not reproduce fitted validation NLL")
        result = (seed, penalty, stats[0], meta["nfev"], stats[-1], f"{head_norm(file):.9f}",
                  validation["hits"], validation["paired"], *(update[key] for key in HEADER[-4:]))
        results.append(result)
        print(*result, sep="\t", flush=True)
    return results


def run(seed, out, penalties):
    with tempfile.TemporaryDirectory(prefix="nerva-h98-l2-") as work:
        for operation in ("export-train", "export-validation"):
            subprocess.run([h97.BINARY, str(seed), "fast", operation, work], check=True)
        return fit_seed(seed, out, Path(work), penalties)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=1, choices=range(1, 4))
    parser.add_argument("--penalty", choices=PENALTIES, help="fit just one penalty")
    args = parser.parse_args()
    penalties = (args.penalty,) if args.penalty else PENALTIES
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    args.out.mkdir(exist_ok=True, parents=True)
    if (args.out / "regularization.tsv").exists():
        raise FileExistsError(args.out / "regularization.tsv")
    for penalty in penalties:
        folder = args.out / f"penalty-{penalty}"
        if folder.exists():
            raise FileExistsError(folder)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        batches = list(pool.map(lambda seed: run(seed, args.out, penalties), h97.SEEDS))
    with (args.out / "regularization.tsv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(HEADER)
        for rows in batches:
            writer.writerows(rows)


if __name__ == "__main__":
    main()
