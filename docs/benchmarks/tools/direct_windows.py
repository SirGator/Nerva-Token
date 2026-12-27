"""Measure four timed interventions on frozen direct-neuron graphs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import permutations
import hashlib
import math
from pathlib import Path
import shutil
import subprocess
import tempfile

from direct_data import read
from direct_frozen_binding import grouped
from direct_stories import measure, write

ROOT = Path(__file__).resolve().parents[1]
BITS = (1, 2, 4, 8)


def run(directory, reference, models, jobs, flag="--windows"):
    subprocess.run(["cargo", "build", "--release", "--locked", "--example", "neural_signal",
                    "--features", "checkpoint"], check=True)
    binary = directory / "neural_signal"
    shutil.copy("target/release/examples/neural_signal", binary)

    def evaluate(row):
        arm, seed = row["arm"], row["seed"]
        model = models / f"{arm}-interval.nvt"
        digest = hashlib.sha256(model.read_bytes()).hexdigest()
        if digest != row["sha256"]:
            raise ValueError("the model differs from its frozen replay")
        out = directory / f"{arm}.tsv"
        seconds, peak = measure(binary, ["--binding-load", flag, model], out)
        print(arm, f"{seconds:.2f} s", flush=True)
        meta = dict(arm=arm, seed=seed, sha256=digest, elapsed_seconds=f"{seconds:.6f}", peak_rss_kib=peak)
        return meta, [dict(arm=arm, seed=seed, **r) for r in read(out)]

    with ThreadPoolExecutor(jobs) as pool:
        records = list(pool.map(evaluate, [r for r in read(reference / "results.tsv") if r["stage"] == "validation"]))
    write(directory / "resources.tsv", [m for m, _ in records])
    write(directory / "predictions.tsv", [r for _, data in records for r in data])


def attribution(scores):
    """Average each increment across all permutations of the *enabled* windows."""
    result = dict.fromkeys(BITS, 0)
    for order in permutations(BITS):
        mask = 0
        for bit in order:
            result[bit] += scores[mask | bit] - scores[mask]
            mask |= bit
    if sum(result.values()) != 24 * (scores[15] - scores[0]):
        raise ValueError("the four contributions must reproduce the joint effect")
    return [result[b] / 24 for b in BITS]


def analyze(group, on, off):
    by_mask = {m: [] for m in range(16)}
    for r in group:
        by_mask[int(r["mask"])].append(r)
    result = []
    for mask, rows in by_mask.items():
        if [int(r["row"]) for r in rows] != list(range(96)):
            raise ValueError("unbalanced mask")
        hits = [0, 0]
        first_errors = [0, 0, 0]
        margin, exact, orders = [], [], [0, 0]
        for i, (row, old, zero) in enumerate(zip(rows, on, off, strict=True)):
            if (old["row"], old["target"], old["prompt"]) != (zero["row"], zero["target"], zero["prompt"]):
                raise ValueError("different control histories")
            if int(old["row"]) != i or (mask == 0 and row["continuation"] != zero["continuation"]
                                     or mask == 15 and row["continuation"] != old["continuation"]):
                raise ValueError("failed to reproduce the uninterrupted or zero-strength condition")
            p, target, out = (old["prompt"].split(), old["target"].split(), row["continuation"].split())
            if (len(p) != 16 or len(target) != 10 or not 1 <= len(out) <= 10
                    or "</s>" in out[:-1] or len(out) < 10 and out[-1] != "</s>"):
                raise ValueError("malformed history or prediction")
            d = float(row["correct_logit"])-float(row["other_logit"])
            if not math.isfinite(d) or out[0] == target[0] and d < 0 or out[0] == target[6] and d > 0:
                raise ValueError("first verb conflicts with the pair of logits")
            if mask & 8:
                prev = by_mask[mask-8][i]
                if (prev["continuation"].split()[0] != out[0]
                        or any(prev[k] != row[k] for k in ("correct_logit", "other_logit"))):
                    raise ValueError("later writing affected the past")
            j = int(p[2] != p[-2])
            orders[j] += 1
            hits[j] += int(target[0] == out[0])
            margin.append(d)
            exact.append(out == target)
            if out != target:
                at = next(i for i, t in enumerate(target) if i >= len(out) or out[i] != t)
                first_errors[0 if at == 0 else 1 if at == 6 else 2] += 1
        if orders != [48, 48]:
            raise ValueError("unbalanced query positions")
        pairs = sum(exact[i] and exact[i^2] for i in range(96) if i & 2 == 0)
        squares = sum(all(exact[i^k] for k in (0, 2, 4, 6)) for i in range(96) if i & 6 == 0)
        result.append(dict(mask=mask, earlier=hits[0], later=hits[1], mean_margin=f"{math.fsum(margin)/96:.8f}",
                           exact=sum(exact), both_queries=pairs, all_orders=squares,
                           first_error_verb1=first_errors[0], first_error_verb2=first_errors[1],
                           first_error_other=first_errors[2]))
    return result


def audit(directory, reference):
    key = ("arm", "seed")
    expected = grouped(reference / "free.tsv", (*key, "stage"))
    metadata = grouped(directory / "resources.tsv", key)
    data = grouped(directory / "predictions.tsv", key)
    if not metadata or set(metadata) != set(data) or set(expected) != {
            (*k, stage) for k in metadata for stage in ("validation", "no-write")}:
        raise ValueError("unmatched models")
    summary, effects, elapsed, rss = [], {}, 0, 0
    for (arm, seed), resources in metadata.items():
        [m] = resources
        on, off = (expected[arm, seed, stage] for stage in ("validation", "no-write"))
        if (len(bytes.fromhex(m["sha256"])) != 32 or any(r["sha256"] != m["sha256"] for r in on + off)
                or not 0 < float(m["elapsed_seconds"]) < math.inf or int(m["peak_rss_kib"]) <= 0):
            raise ValueError("unmatched model or missing resource information")
        elapsed += float(m["elapsed_seconds"])
        rss = max(rss, int(m["peak_rss_kib"]))
        rows = analyze(data[arm, seed], on, off)
        summary.extend(dict(arm=arm, seed=seed, **r) for r in rows)
        scores = [r["both_queries"] for r in rows]
        effects[arm] = scores
        print(seed, arm, "off", scores[0], "all", scores[15],
              "omit", [scores[15-b] for b in BITS], "alone", [scores[b] for b in BITS],
              "mean gains", [round(x, 3) for x in attribution(scores)])
    print("seconds", elapsed, "peak KiB", rss)
    return summary, effects


def report(directory, reference):
    summary, effects = audit(directory, reference)
    if read(directory / "summary.tsv") != [{k: str(v) for k, v in r.items()} for r in summary]:
        raise ValueError("summary does not match the saved predictions")
    return effects


def combined(directory, reference):
    scores = []
    for seed in range(14701, 14704):
        sub = Path() if seed == 14701 else Path(str(seed))
        run_scores = report(directory / sub, reference / sub)
        expected = {"gate27", "mixed"}
        if seed == 14701:
            expected.update({"gate54", "gate108", "brook27", "brook54", "brook108"})
        if set(run_scores) != expected or any(int(r["seed"]) != seed for r in read(directory / sub / "resources.tsv")):
            raise ValueError("unexpected set of validation models")
        scores.append(run_scores["gate27"])
    print("consistent loss of 12 or more", [b for b in BITS if all(s[15]-s[15-b] >= 12 for s in scores)])
    print("sufficient subsets", [i for i in range(15) if all(s[i] >= max(34, s[15]-2) for s in scores)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=ROOT / "direct-binding-blocks-replay")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--models", type=Path)
    group.add_argument("--report", type=Path)
    group.add_argument("--combined", type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if args.combined:
        return combined(args.combined, args.reference)
    if args.report:
        return report(args.report, args.reference)
    directory = Path(tempfile.mkdtemp(prefix="nerva-windows-"))
    print(directory, flush=True)
    run(directory, args.reference, args.models, args.jobs)
    rows, _ = audit(directory, args.reference)
    write(directory / "summary.tsv", rows)


if __name__ == "__main__":
    main()
