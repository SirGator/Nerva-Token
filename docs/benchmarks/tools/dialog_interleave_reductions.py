"""Compare three CUDA revisions on identical direct learning jobs and recorded trajectories."""

import argparse
import csv
import gzip
import io
import json
from itertools import permutations
from pathlib import Path
from statistics import median

import dialog_interleave as run
import dialog_profile as profile

MODES = ("host", "device", "panel")
ORDER = tuple(k for group in permutations(MODES) for k in group)


def measure(directory, binaries, device):
    jobs = []
    data, recipe = run.setup("turns1", 512)
    corpus = run.format_pairs(data)
    for i, mode in enumerate(ORDER):
        path = directory / f"{i:02}-{mode}"
        path.mkdir(parents=True)
        (path / "train.tsv").write_text(corpus, encoding="utf-8")
        check = run.jobs.train(
            path, recipe + ["--cuda-interleave"], binary=binaries[mode], device=device
        )
        job = run.record(check)
        print(i, mode, job["meta"]["elapsed_s"], flush=True)
        jobs.append(dict(mode=mode, **job))
    return jobs


def check(jobs):
    data, recipe = run.setup("turns1", 512)
    engines, reference, resources = {}, {}, {}
    for mode, job in zip(ORDER, jobs, strict=True):
        if mode != job["mode"]:
            raise ValueError("unbalanced sequence")
        state = run.check_run(job, data, recipe, True)
        meta = job["meta"]
        for k, v in (("device", meta["device"]), ("model", state)):
            if v != reference.setdefault(k, v):
                raise ValueError("changed device, history or final weights")
        if meta["engine_sha256"] != engines.setdefault(mode, meta["engine_sha256"]):
            raise ValueError("changed executable")
        resources.setdefault(mode, []).append(meta)
    if len(set(engines.values())) != len(MODES):
        raise ValueError("duplicate executable")
    return reference, resources


def report(jobs):
    ref, resources = check(jobs)
    print("model", *ref["model"][:2])
    for key, rows in resources.items():
        durations = [v["elapsed_s"] for v in rows]
        print(
            key,
            "median s",
            round(median(durations), 4),
            "median training s",
            median(float(job["curve"][-1]["seconds"]) for job in jobs if job["mode"] == key),
            "total CPU s",
            sum(t["cpu_s"] for t in rows),
            "max KiB, MiB",
            *(max(v[k] for v in rows) for k in ("peak_rss_kib", "sampled_peak_mib")),
            "times",
            *(round(x, 4) for x in durations),
        )
    for other in ("host", "panel"):
        matched = zip(resources["device"], resources[other], strict=True)
        print("device faster than", other, sum(a["elapsed_s"] < b["elapsed_s"] for a, b in matched))


def time_profile(record):
    hashes = {}
    for pair in ("delta", "oja"):
        for size in (8, 16, 32, 64):
            times = []
            for i in range(4):
                name = f"{pair}/r{i}/b{size}.tsv"
                rows = list(csv.DictReader(io.StringIO(record[name]), delimiter="\t"))
                shape, values = profile.summarize(rows)
                if len(rows) != 32 or shape != (1220, 47620, size, 42, 2):
                    raise ValueError("different workload")
                for v in rows:
                    k = (size, v["oja"])
                    if v["sha256"] != hashes.setdefault(k, v["sha256"]):
                        raise ValueError("different preflight")
                times.append(values)
            for local in (False, True):
                print(
                    pair,
                    size,
                    "oja",
                    local,
                    "forward backward total [reference A/B, interleaved A/B]",
                    *(
                        round(median(times[i][packed, local][key] for i in versions), 3)
                        for key in range(3)
                        for packed in (False, True)
                        for versions in ((0, 3), (1, 2))
                    ),
                )
    if len(record) != 32:
        raise ValueError("unmatched trajectory profile")


def save(path, value):
    raw = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    with path.open("xb") as f:
        f.write(gzip.compress(raw, mtime=0))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--device", type=int, default=0)
    cli.add_argument("--binary", nargs=3, type=Path, metavar=("HOST", "DEVICE", "PANEL"))
    cli.add_argument("--profiles", action="store_true")
    args = cli.parse_args()
    if args.train:
        if not args.binary or args.archive.exists() or args.profiles:
            cli.error("specify three executables and a fresh destination")
        jobs = measure(args.train, dict(zip(MODES, args.binary, strict=True)), args.device)
        check(jobs)
        save(args.archive, jobs)
    raw = json.loads(gzip.decompress(args.archive.read_bytes()))
    (time_profile if args.profiles else report)(raw)


if __name__ == "__main__":
    main()
