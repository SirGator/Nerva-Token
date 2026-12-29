"""Factor the usefulness of stimulus interactions by propagation and source choice."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import hashlib
import io
from itertools import product
from pathlib import Path
import shutil
from statistics import mean
import subprocess

from direct_interaction import BOOKS, check_projections, lib, measure, read, write
from direct_local_positive import SEEDS, cross, cutoff, ROOT as positive

ROOT = lib.ROOT / "direct-local-interaction"
# Formation, motion of presynaptic sources, and the arms trained under that rule.
ARCHIVES = {
    "signed": (cross.ROOT, "Cross"), "late": (cutoff.ROOT, "Cutoff"),
    "early": (positive, "Positive"),
}
CONDITIONS = tuple((group, "both", mode) for group, mode in product(ARCHIVES, ("live", "off"))) + (
    ("early", "excitatory", "live"), ("early", "inhibitory", "live"), ("early", "neither", "live"))
TASKS = tuple((group, arm, mode, seed) for (group, arm, mode), seed in product(CONDITIONS, SEEDS))


def checkpoints(archives=ARCHIVES):
    result = {}
    for group, (directory, _) in archives.items():
        for r in read(directory / "results.tsv"):
            key = group, r["arm"], int(r["seed"])
            if len(bytes.fromhex(r["sha256"])) != 32 or result.setdefault(key, r["sha256"]) != r["sha256"]:
                raise ValueError(f"checkpoint mismatch in original archive {key}")
    return result


def collect(directory, books, models, jobs):
    lib.verify_files(books, False)
    expected = checkpoints()
    directory.mkdir(parents=True)
    subprocess.run(["cargo", "build", "--release", "--locked", "--example", "neural_signal",
                    "--features", "checkpoint"], check=True)
    binary = directory / "neural_signal"
    shutil.copy("target/release/examples/neural_signal", binary)
    (directory / "engine.sha256").write_text(hashlib.sha256(binary.read_bytes()).hexdigest() + "\n")
    # Each worker only reads the checkpoint from its original training directory.
    def evaluate(task):
        group, arm, mode, seed = task
        name = f"NERVA-Token-Local-{ARCHIVES[group][1]}-{SEEDS[0]}"
        model = models / name / f"{seed}-{arm}.nvt"
        digest = hashlib.sha256(model.read_bytes()).hexdigest()
        if digest != expected[group, arm, seed]:
            raise ValueError(f"unmatched model {task}")
        out = directory / f"{group}-{arm}-{mode}-{seed}.tsv"
        seconds, peak = measure(binary, ["--library", "--interaction", books, model, mode], out)
        print(*task, f"{seconds:.2f} s", flush=True)
        return [dict(group=group, arm=arm, seed=seed, sha256=digest, elapsed_seconds=f"{seconds:.6f}",
                     peak_rss_kib=peak, **r) for r in read(out)]

    with ThreadPoolExecutor(jobs) as pool:
        rows = list(pool.map(evaluate, TASKS))
    write(directory / "results.tsv", [r for group in rows for r in group])


def checked(rows, hashes, conditions=CONDITIONS, seeds=SEEDS):
    by_task = {key: [] for key in conditions}
    for r in rows:
        key = r["group"], r["arm"], r["mode"]
        if key not in by_task:
            raise ValueError(f"unplanned condition {key}")
        by_task[key].append(r)
    for (group, arm, mode), records in by_task.items():
        ref = {(s, 0, b): {"sha256": hashes[group, arm, s]} for s, b in product(seeds, BOOKS)}
        # check_projections handles one example process per (seed,mode).
        with redirect_stdout(io.StringIO()):
            check_projections(records, ref, [(s, 0, mode) for s in seeds])
    return by_task


def summarize(records):
    nll, additive, kl = [mean(float(r[key]) for r in records) for key in ("nll", "additive_nll", "kl")]
    variance, residual = [sum(float(r[key]) for r in records) for key in ("variation", "residual")]
    count, hit, other, flips = [sum(int(r[key]) for r in records) for key in
                                ("scored", "hits", "additive_hits", "changed")]
    return dict(nll=nll, additive_nll=additive, extra=additive-nll, kl=kl, scored=count, hits=hit,
                additive_hits=other, changed=flips, share=residual/variance if variance else None)


def paired(values, label, minimum=None):
    graph = [mean(values[s,b] for b in BOOKS) for s in SEEDS]
    book = [mean(values[s,b] for s in SEEDS) for b in BOOKS]
    print(label, f"{mean(graph):.8f}", "seeds", lib.fmt(graph), "books", lib.fmt(book))
    return minimum is not None and mean(graph) >= minimum and sum(x > 0 for x in graph) >= 6 and min(book) > 0


def report(directory):
    if len(bytes.fromhex((directory/"engine.sha256").read_text())) != 32:
        raise ValueError("invalid binary hash")
    tasks = checked(read(directory/"results.tsv"), checkpoints())
    values, processes = {}, []
    for key, records in tasks.items():
        total = summarize(records)
        print(*key, " ".join(f"{k}={v:.8f}" if isinstance(v, float) else f"{k}={v}"
                             for k, v in total.items()))
        processes.extend(next(r for r in records if int(r["seed"]) == s) for s in SEEDS)
        values[key] = {(s, b): summarize([r for r in records if (int(r["seed"]), int(r["book"])) == (s, b)])
                       for s, b in product(SEEDS, BOOKS)}
    signed, late, early = (values[g, "both", "live"] for g in ARCHIVES)
    signal = paired({k: late[k]["extra"]-v["extra"] for k, v in signed.items()}, "late effect on extra", .02)
    quality = {k: v["nll"]-late[k]["nll"] for k, v in signed.items()}
    paired(quality, "late effect on quality")
    print("primary", signal and mean(quality.values()) > 0)
    for g in ARCHIVES:
        live, off = (values[g, "both", m] for m in ("live", "off"))
        for label in ("nll", "extra"):
            paired({k: v[label]-off[k][label] for k, v in live.items()}, f"{g} live minus off {label}")
    for label in ("nll", "extra"):
        paired({k: v[label]-late[k][label] for k, v in early.items()}, f"early minus late {label}")
        a, b, c, d = (values["early", arm, "live"] for arm in cross.CROSS)
        for name, effect in [("E", lambda a,b,c,d:(a-c+b-d)/2),
                             ("I", lambda a,b,c,d:(a-b+c-d)/2), ("joint", lambda a,b,c,d:a-b-c+d)]:
            paired({k: effect(*(x[k][label] for x in (a,b,c,d))) for k in a}, f"{name} {label}")
    print("seconds", sum(float(r["elapsed_seconds"]) for r in processes),
          "peak KiB", max(int(r["peak_rss_kib"]) for r in processes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--books", type=Path, default=Path("../../Messungen/token-text/gutenberg-expanded"))
    parser.add_argument("--models", type=Path, default=Path("../../Messungen"))
    parser.add_argument("--jobs", type=int, default=6)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--export-dir", type=Path)
    group.add_argument("--report", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.export_dir:
        collect(args.export_dir, args.books, args.models, args.jobs)
    report(args.export_dir or args.report)
