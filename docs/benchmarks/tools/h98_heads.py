"""Export H97 All and Raw FP32 heads for H98 and measure their fitting cost."""
import argparse
import csv
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from itertools import product
from pathlib import Path
from time import perf_counter

import h97_head as h97

ROOT = Path(__file__).resolve().parents[1]
FITS = ("All", "Raw")
HEADER = "seed fit targets steps nfev objective_targets export_seconds fit_seconds".split()


def save(path, native):
    import numpy as np
    packed = np.column_stack((native[1:].T, native[0])).astype("<f4")
    if packed.shape != (135, 251) or not np.isfinite(packed).all():
        raise ValueError(f"{path}: invalid native head")
    np.savetxt(path, packed, fmt="%.9g", delimiter="\t")
    restored = np.loadtxt(path, dtype="<f4", delimiter="\t")
    if packed.tobytes() != restored.tobytes():
        raise ValueError(f"{path}: FP32 round trip changed weights")


def check_initial(seed, values):
    with (ROOT / "h97-paired.tsv").open(encoding="utf-8", newline="") as stream:
        expected = {r["phase"]: r["nll_or_objective"] for r in csv.DictReader(stream, delimiter="\t")
                    if int(r["seed"]) == seed and r["neurons"] == "1000" and r["mode"] == "fast"
                    and r["weight"] == "0" and r["update"] == "0"}
    actual = dict(csv.reader(values.splitlines(), delimiter="\t"))
    if set(expected) != {"validation", "test"} or actual != expected:
        raise ValueError(f"{seed}: initial losses differ from the H97 paired run")


def export(seed, ref):
    import numpy as np
    timings, heads = [], {}
    command = [h97.BINARY, str(seed), "fast"]
    with tempfile.TemporaryDirectory(prefix="nerva-h98-") as directory:
        work = Path(directory)
        start = perf_counter()
        subprocess.run([*command, "export-train", work], check=True)
        x, y = h97.data(work, "train", 256)
        elapsed = perf_counter() - start
        verbs = np.unique(y[18::22])
        if len(verbs) != 8:
            raise ValueError("unexpected training vocabulary")
        # No validation or test rows are needed for either fit.
        fitted = {}
        for fit in FITS:
            metadata = {}
            start = perf_counter()
            native, stats = h97.solve(x, y, fit, diagnostics=metadata)
            seconds = perf_counter() - start
            fitted[fit] = native, stats
            filename = f"{seed}-{fit.lower()}.tsv"
            save(work / filename, native)
            calls = metadata["nfev"]
            row = (seed, fit.lower(), len(y), stats[0], calls, calls * len(y),
                   f"{elapsed:.6f}", f"{seconds:.6f}")
            timings.append(row)
            print(*row, sep="\t", flush=True)
        initial = subprocess.check_output([*command, "export-eval", work], text=True)
        check_initial(seed, initial)
        for fit, (native, stats) in fitted.items():
            for record in h97.score(seed, "fast", work, fit, native, stats, verbs):
                expected = ref[record[:4]]
                if [str(v) for v in record[4:]] != expected:
                    raise ValueError(f"H97 mismatch {record[:4]}: {record[4:]} vs {expected}")
            filename = f"{seed}-{fit.lower()}.tsv"
            heads[filename] = (work / filename).read_bytes()
    return timings, heads


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=1, choices=range(1, 4))
    args = parser.parse_args()
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    # Keep one-off numerical library loading outside both timers.
    for module in ("numpy", "scipy.linalg", "scipy.optimize", "scipy.special"):
        import_module(module)

    args.out.mkdir(parents=True, exist_ok=True)
    names = [f"{s}-{f.lower()}.tsv" for s, f in product(h97.SEEDS, FITS)]
    for name in [*names, "fit.tsv"]:
        if (args.out / name).exists():
            raise FileExistsError(args.out / name)
    with (ROOT / "h97-head.tsv").open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t")
        if next(reader) != h97.HEADER:
            raise ValueError("invalid H97 reference")
        ref = {(int(seed), mode, fit, split): values
               for seed, mode, fit, split, *values in reader}
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        batches = list(pool.map(lambda seed: export(seed, ref), h97.SEEDS))
    # Do not publish any head until all H97 checks pass.
    for _, heads in batches:
        for name, payload in heads.items():
            with (args.out / name).open("xb") as stream:
                stream.write(payload)
    with (args.out / "fit.tsv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(HEADER)
        for rows, _ in batches:
            writer.writerows(rows)


if __name__ == "__main__":
    main()
