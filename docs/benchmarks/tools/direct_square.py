"""Audit the two-by-two place/query interaction for four frozen direct graphs."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean, median
import argparse
import hashlib
import math
import shutil
import subprocess
import tempfile

from direct_data import read
from direct_stories import measure, write

ROOT = Path(__file__).resolve().parents[1]
PERIODS = (2, 3, 4, 6)
MODES = ("keep", "clear-traces", "clear-cells", "clear-both")


def audit(path):
    trials = defaultdict(list)
    for r in read(path):
        trials[int(r["period"]), r["intervention"]].append(r)
    if set(trials) != set(product(PERIODS, MODES)):
        raise ValueError("unexpected model or intervention")
    for t in PERIODS:
        arm = "short-long" if t == 4 else f"short-long-{t}"
        base = ROOT / ("direct-binding-course" if t == 4 else "direct-binding-period")
        old = {int(r["row"]): r for r in read(base / "free.tsv")
               if r["stage"] == "validation" and r["order"] == arm}
        runs = set()
        for mode in MODES:
            group = trials[t, mode]
            if [int(r["row"]) for r in group] != [i for i in range(192) if i & 4 == 0]:
                raise ValueError("missing or duplicate query pair")
            same = []
            both, all_four, changes, relevant = 0, 0, 0, 0
            interaction, query, assignment = [], [], []
            for r in group:
                i = int(r["row"])
                a, b = [old[j]["target"].split()[0] for j in [i, i ^ 4]]
                if (r["a"], r["b"]) != (a, b) or a == b:
                    raise ValueError("label disagreement")
                y = tuple(r[k] for k in ("y0t", "y0b", "y1t", "y1b"))
                if mode == "keep" and list(y[:2]) != [old[j]["continuation"].split()[0] for j in [i, i ^ 4]]:
                    raise ValueError("frozen decision changed")
                d = [float(r[k]) for k in ("d0t", "d0b", "d1t", "d1b")]
                rms = [float(r[k]) for k in ("rms0", "rms1", "assign_t", "assign_b")]
                j = (d[0] - d[1]) - (d[2] - d[3])
                if not all(map(math.isfinite, d+rms)) or min(rms) < 0:
                    raise ValueError("invalid logit measurement")
                if mode == "clear-both":
                    same.append((y, d, rms))
                    if y[:2] != y[2:] or d[:2] != d[2:] or rms[2:] != [0., 0.] or j != 0:
                        raise ValueError("unexpected history after state clearing")
                if y == (a, b, b, a) and (d[0] < 0 or d[1] > 0 or d[2] > 0 or d[3] < 0):
                    raise ValueError("decision and sign disagree")
                changes += y[0] != y[1]
                both += y[:2] == (a, b)
                relevant += sum(token in (a, b) for token in y[:2])
                all_four += y == (a, b, b, a)
                interaction.append(j)
                query.extend(rms[:2])
                assignment.extend(rms[2:])
                runs.add(tuple(r[k] for k in ("elapsed_seconds", "peak_rss_kib", "sha256")))
            if same and (len({item[0] for item in same}) != 1 or len({item[2][0] for item in same}) != 1):
                raise ValueError("a common final prefix produced different outputs after clearing")
            print(t, mode, "relevant", relevant, "changes", changes, "both", both, "four", all_four,
                  "positive", sum(v > 0 for v in interaction),
                  "mean J, mean |J|, median J, rms query, rms assignment",
                  *(f"{v:.7g}" for v in [mean(interaction), mean(map(abs, interaction)), median(interaction),
                                         mean(query), mean(assignment)]))
        if len(runs) != 1:
            raise ValueError("mixed graph archives or runs")
        print(t, "seconds RSS KiB SHA256", *next(iter(runs)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--models", nargs=4, type=Path, help="frozen models for periods 2, 3, 4 and 6")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    if args.report:
        audit(args.report)
        return
    if not args.models:
        parser.error("--models or --report required")
    subprocess.run(["cargo", "build", "--release", "--locked", "--example", "neural_signal",
                    "--features", "checkpoint"], check=True)
    directory = Path(tempfile.mkdtemp(prefix="nerva-square-"))
    print(directory, flush=True)
    binary = directory / "neural_signal"
    shutil.copy("target/release/examples/neural_signal", binary)

    def evaluate(job):
        t, archive = job
        path = directory / f"{t}.tsv"
        seconds, rss = measure(binary, ["--binding-square", archive], path)
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        return [dict(**r, elapsed_seconds=f"{seconds:.6f}", peak_rss_kib=rss, sha256=digest) for r in read(path)]

    with ThreadPoolExecutor(args.jobs) as pool:
        rows = [r for result in pool.map(evaluate, zip(PERIODS, args.models)) for r in result]
    output = directory / "results.tsv"
    write(output, rows)
    audit(output)


if __name__ == "__main__":
    main()
