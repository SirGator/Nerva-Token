"""Replay validation from frozen two-location graphs and intervene only on new trace writes."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import math
import shutil
import subprocess
import tempfile

from direct_binding import check_sentences
from direct_data import read
from direct_stories import measure, write

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("nll", "verb_nll", "teacher1", "teacher2", "free1", "free2", "exact", "both_queries", "all_orders")
WORDS = ("row", "prompt", "target", "continuation")


def verify(summary, rows, prompts):
    if (len(rows) != 96 or any(r["stage"] != summary["stage"] for r in rows)
            or (summary["phase"], summary["frame"], summary["animals"], summary["vocab"],
                summary["rows"]) != ("Frozen", "short", "12", "109", "96")
            or any(int(summary[k]) for k in ("train_targets", "updates"))
            or any(not 0 <= float(summary[k]) < math.inf for k in ("nll", "verb_nll"))
            or any(not 0 <= int(summary[k]) <= 96 for k in ("teacher1", "teacher2"))):
        raise ValueError("unexpected frozen run")
    check_sentences(rows, summary, prompts, query=2, length=16)


def grouped(path, key, stage=None):
    data = defaultdict(list)
    for r in read(path):
        if stage is None or r["stage"] == stage:
            data[tuple(r[k] for k in key)].append(r)
    return data


def audit(directory, training):
    tag = ("arm", "duration")
    baseline = grouped(training / "results.tsv", tag, "validation")
    old_free = grouped(training / "free.tsv", tag, "validation")
    summary = grouped(directory / "results.tsv", tag)
    outputs = grouped(directory / "free.tsv", (*tag, "stage"))
    if not baseline.keys() == old_free.keys() == summary.keys() or not baseline:
        raise ValueError("missing or extra models")
    prompts, elapsed, rss = {}, 0, 0
    for key, pair in summary.items():
        if [r["stage"] for r in pair] != ["validation", "no-write"] or len(baseline[key]) != 1:
            raise ValueError("unmatched intervention")
        expected = baseline[key][0]
        if len({(r["sha256"], r["elapsed_seconds"], r["peak_rss_kib"]) for r in pair}) != 1:
            raise ValueError("model or process changed at ablation")
        responses = []
        for r in pair:
            group = outputs.pop(key + (r["stage"],))
            responses.append(group)
            verify(r, group, prompts)
            if (r["seed"] != expected["seed"] or len(bytes.fromhex(r["sha256"])) != 32
                    or any(row["sha256"] != r["sha256"] or row["seed"] != r["seed"] for row in group)):
                raise ValueError("unmatched archive")
        if any(pair[0][field] != expected[field] for field in FIELDS):
            raise ValueError("frozen checkpoint failed to reproduce the training report")
        for old, live, off in zip(old_free[key], *responses, strict=True):
            if (any(old[f] != live[f] for f in WORDS) or any(live[f] != off[f] for f in WORDS[:3])):
                raise ValueError("different decoded answers or unpaired prompts")
        elapsed += float(pair[0]["elapsed_seconds"])
        rss = max(rss, int(pair[0]["peak_rss_kib"]))
        print(key, "exact", *(r["exact"] for r in pair), "both", *(r["both_queries"] for r in pair),
              "square", *(r["all_orders"] for r in pair), "verb", *(r["verb_nll"] for r in pair))
    if outputs:
        raise ValueError("additional prompts")
    print("seconds", elapsed, "peak KiB", rss)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, default=ROOT / "direct-binding-practice")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--models", type=Path)
    group.add_argument("--report", type=Path)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    if args.report:
        return audit(args.report, args.training)
    baseline = grouped(args.training / "results.tsv", ("arm", "duration"), "validation")
    directory = Path(tempfile.mkdtemp(prefix="nerva-frozen-bind-"))
    print(directory, flush=True)
    subprocess.run(["cargo", "build", "--release", "--locked", "--example", "neural_signal",
                    "--features", "checkpoint"], check=True)
    binary = directory / "neural_signal"
    shutil.copy("target/release/examples/neural_signal", binary)

    def replay(key):
        arm, duration = key
        path = args.models / f"{arm}-{duration}.nvt"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        out = directory / f"{arm}-{duration}.tsv"
        detail = out.with_suffix(".free")
        seconds, peak = measure(binary, ["--binding-load", "--replay", "validation", path, detail], out)
        common = dict(arm=arm, duration=duration, seed=baseline[key][0]["seed"], sha256=digest)
        records = [dict(**common, **r, elapsed_seconds=f"{seconds:.6f}", peak_rss_kib=peak) for r in read(out)]
        return records, [dict(**common, **r) for r in read(detail)]

    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(replay, baseline))
    write(directory / "results.tsv", [r for records, _ in results for r in records])
    write(directory / "free.tsv", [r for _, answers in results for r in answers])
    audit(directory, args.training)


if __name__ == "__main__":
    main()
