"""Fit regularized native logits on frozen H95 Fast states and audit paired predictions."""
import argparse
import csv
import math
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

BINARY = Path(__file__).resolve().parents[3] / "target/release/examples/fit_native"
PENALTY = 1e-8
FITS = ("All", "W32", "Verb", "Raw")
SPLITS = (("train", 256), ("validation", 64), ("test", 64))
HEADER = ("seed mode fit split steps grad_inf objective train_nll max_drift cases "
          "nll verb_nll hits restricted paired preference switched").split()


def data(path, name, size):
    import numpy as np
    y = np.fromfile(path / f"{name}.targets", dtype="<u4")
    x = np.fromfile(path / f"{name}.bin", dtype="<f4").reshape(size * 22, 250)
    if y.shape != (size * 22,) or y.max() >= 135 or not np.isfinite(x).all():
        raise ValueError(f"invalid {name} rows")
    return np.column_stack((np.ones(len(y)), x)), y


def solve(x, y, fit, *, diagnostics=None, l2=PENALTY):
    import numpy as np
    from scipy.linalg import solve_triangular
    from scipy.optimize import minimize

    verb = np.arange(len(y)) % 22 == 18
    weights = np.where(verb, 32. if fit == "W32" else 1., float(fit != "Verb"))
    keep = weights > 0
    x, y, w = x[keep], y[keep], weights[keep] / weights.sum()
    eye = np.eye(x.shape[1])
    r = eye
    if fit != "Raw":
        chol = np.linalg.cholesky(.02 * (x.T @ (w[:, None] * x)) + l2 * eye)
        r = solve_triangular(chol.T, eye)
    # W = R B gives logits X R B and the original penalty on W, including bias.
    inputs, penalty = x @ r, l2 * (r.T @ r)
    rows = np.arange(len(y))

    def objective(flat):
        b = flat.reshape(x.shape[1], 135)
        scores = inputs @ b
        scores -= scores.max(axis=1, keepdims=True)
        truth = scores[rows, y]
        np.exp(scores, out=scores)
        total = scores.sum(axis=1)
        reg = penalty @ b
        loss = w @ (np.log(total) - truth) + .5 * np.sum(b * reg)
        scores /= total[:, None]
        scores[rows, y] -= 1
        scores *= w[:, None]
        return loss, (inputs.T @ scores + reg).ravel()

    result = minimize(objective, np.zeros(251 * 135), jac=True, method="L-BFGS-B",
                      options=dict(maxiter=300, gtol=1e-7, ftol=1e-12))
    if not result.success and result.nit != 300:
        raise RuntimeError(result.message)
    if diagnostics is not None:
        diagnostics["nfev"] = result.nfev
    b = result.x.reshape(251, 135)
    native = r @ b
    if not np.allclose(inputs @ b, x @ native, atol=1e-7, rtol=1e-10):
        raise ValueError("preconditioner did not fold into the head")
    nll = result.fun - .5 * l2 * np.sum(native * native)
    scores = x @ native
    native_nll = w @ (np.logaddexp.reduce(scores, axis=1) - scores[rows, y])
    if not np.isclose(nll, native_nll, atol=1e-8, rtol=1e-8):
        raise ValueError("native weighted loss disagrees with transformed objective")
    return native, (result.nit, abs(result.jac).max(), result.fun, nll)


def measure(seed, mode, path):
    import numpy as np

    command = [BINARY, str(seed), mode]
    subprocess.run([*command, "export", path], check=True)
    x, y = data(path, "train", 256)
    verbs = np.unique(y[18::22])
    if len(verbs) != 8:
        raise ValueError("expected eight verbs")
    for fit in FITS:
        native, stats = solve(x, y, fit)
        yield from score(seed, mode, path, fit, native, stats, verbs)


def score(seed, mode, path, fit, native, stats, verbs, *, validation_only=False):
    import numpy as np
    from scipy.special import logsumexp

    command = [BINARY, str(seed), mode]
    with (path / "head.bin").open("wb") as stream:
        native[0].astype("<f4").tofile(stream)
        native[1:].T.astype("<f4").tofile(stream)
    subprocess.run([*command, "score-validation" if validation_only else "score", path], check=True)
    for name, size in SPLITS:
        if validation_only and name != "validation":
            continue
        features, labels = data(path, name, size)
        scores = np.fromfile(path / f"{name}.logits", dtype="<f4").reshape(len(labels), 135)
        logits = scores.astype(float)
        drift = np.max(np.abs(logits - features @ native))
        loss = logsumexp(logits, axis=1) - logits[np.arange(len(labels)), labels]
        v, truth = logits[18::22], labels[18::22]
        predicted = 134 - v[:, ::-1].argmax(axis=1)
        restricted = verbs[::-1][v[:, verbs[::-1]].argmax(axis=1)]
        i = np.arange(size)
        if np.any(truth == truth[i ^ 1]):
            raise ValueError("wrong pairing")
        correct = predicted == truth
        choice = v[i, truth] > v[i, truth[i ^ 1]]
        yield (seed, mode, fit, name, *stats, drift, size, loss.mean(), loss[18::22].mean(),
               correct.sum(), (restricted == truth).sum(), np.all(correct.reshape(-1, 2), 1).sum(),
               np.all(choice.reshape(-1, 2), 1).sum(), (predicted[::2] != predicted[1::2]).sum())


def replay(task):
    seed, mode = task
    with tempfile.TemporaryDirectory(prefix="nerva-h97-") as directory:
        return list(measure(seed, mode, Path(directory)))


def report(path):
    results = {}
    with path.open(encoding="utf-8", newline="") as stream:
        r = csv.DictReader(stream, delimiter="\t")
        if r.fieldnames != HEADER:
            raise ValueError("wrong header")
        for row in r:
            key = int(row["seed"]), row["mode"], row["fit"], row["split"]
            stats = {k: float(row[k]) for k in HEADER[4:]}
            if (key in results or key[:2] not in JOBS or key[2] not in FITS
                    or (key[3], stats["cases"]) not in SPLITS
                    or not all(math.isfinite(v) and v >= 0 for v in stats.values())
                    or not 1 <= stats["steps"] <= 300 or stats["objective"] < stats["train_nll"]
                    or not stats["paired"] <= stats["preference"] <= stats["cases"] / 2
                    or not stats["paired"] <= stats["switched"] <= stats["cases"] / 2
                    or not 2 * stats["paired"] <= stats["hits"] <= stats["restricted"] <= stats["cases"]):
                raise ValueError(f"invalid results {key}")
            results[key] = stats
    if len(results) != len(JOBS) * len(FITS) * len(SPLITS):
        raise ValueError("missing results")
    print("mode\tfit\tsplit\tnll\tverb_nll\thits\trestricted\tpaired\tpreference\tswitched")
    for mode, fit, (split, _) in product(MODES, FITS, SPLITS):
        group = [results[s, mode, fit, split] for s in SEEDS]
        averages = [sum(a[k] for a in group) / len(group) for k in ("nll", "verb_nll")]
        sums = [int(sum(a[k] for a in group)) for k in HEADER[12:]]
        print(mode, fit, split, *(f"{v:.5f}" for v in averages), *sums, sep="\t")


SEEDS = range(13501, 13504)
MODES = ("fast", "no-write")
JOBS = tuple(product(SEEDS, MODES))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--reproduce", action="store_true")
    parser.add_argument("--jobs", type=int, default=1, choices=range(1, 4))
    args = parser.parse_args()
    if args.reproduce:
        if args.data.exists():
            raise FileExistsError(args.data)
        for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[key] = "1"
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            batches = list(pool.map(replay, JOBS))
        with args.data.open("x", encoding="utf-8", newline="") as out:
            writer = csv.writer(out, delimiter="\t", lineterminator="\n")
            writer.writerow(HEADER)
            for batch in batches:
                writer.writerows(batch)
    report(args.data)
