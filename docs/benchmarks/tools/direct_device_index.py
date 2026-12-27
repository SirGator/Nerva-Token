"""Paired resident sparse-layout comparison with an exact stream of training and output values."""
from pathlib import Path
import argparse
import hashlib
import math
import shutil
import subprocess
import tempfile

from direct_device import STAGES, read, trial, write

N, V, FEEDBACK = 1_000_000, 32_768, 128
ORDER = [(k, pair, mode) for k in (4, 16) for pair in (1, 2)
         for mode in (("build", "reuse") if pair == 1 else ("reuse", "build"))]
LEARNING = [f"{phase}.{i}" for phase in STAGES[2:5] for i in range(1, 4)]
TRACE = STAGES[:2] + LEARNING + STAGES[5:]


def audit(rows):
    if len(rows) != len(TRACE) * len(ORDER):
        raise ValueError("incomplete study")
    digests, timings = {}, {}
    for i, key in enumerate(ORDER):
        degree, pair, mode = key
        entries = rows[i * len(TRACE):(i + 1) * len(TRACE)]
        if [r["stage"] for r in entries] != TRACE:
            raise ValueError("invalid trial stages")
        for r in entries:
            if ((int(r["neurons"]), int(r["vocab"])) != (N, V)
                    or (int(r["degree"]), int(r["pair"]), r["indices"]) != key
                    or int(r["samples"]) < 1 or int(r["sampled_peak_mib"]) < 1
                    or int(r["peak_rss_kib"]) <= 0 or not 0 < float(r["seconds"]) < math.inf
                    or len(bytes.fromhex(r["sha256"])) != 32
                    or digests.setdefault(degree, r["sha256"]) != r["sha256"]):
                raise ValueError(f"mismatched graph, sample or binary trace at {key}")
            stage = r["stage"]
            count = 0 if stage in ("build", "device", "upload") else FEEDBACK if stage == "cuda_greedy" else 22
            if int(r["count"]) != count:
                raise ValueError("different workload")
            if stage in LEARNING and not 0 <= float(r["nll"]) < math.inf:
                raise ValueError("invalid training loss")
            if stage in STAGES[6:] and int(r["device_bytes"]) != 4 * (10*N + 6*N*degree + V + 17):
                raise ValueError("unexpected inference storage")
            if stage == "cuda_prompt" and not 0 <= float(r["max_logit_error"]) <= 2e-5:
                raise ValueError("unexpected CPU discrepancy")
        total = sum(float(r["seconds"]) for r in entries if r["stage"] in LEARNING)
        warm = total - float(entries[2]["seconds"])
        timings[key] = warm
        print(key, f"seconds {total:.4f} warm {warm:.4f} targets/s {198/total:.3f}",
              "rss", max(int(r["peak_rss_kib"]) for r in entries), "sampled", entries[-1]["sampled_peak_mib"])
    for degree in (4, 16):
        for pair in (1, 2):
            ratio = timings[degree, pair, "reuse"]/timings[degree, pair, "build"]
            print(degree, pair, "time saved after first", f"{1 - ratio:.3%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.report:
        return audit(read(args.report))
    subprocess.run(["cargo", "build", "--release", "--locked", "--example", "neural_device",
                    "--features", "cuda,checkpoint"], check=True)
    root = Path(tempfile.mkdtemp(prefix="nerva-device-index-"))
    print(root, flush=True)
    rows = []
    for degree, pair, mode in ORDER:
        directory = root / f"{degree}-{pair}-{mode}"
        directory.mkdir()
        binary = directory / "run"
        probe = directory / "trace.bin"
        shutil.copy("target/release/examples/neural_device", binary)
        print(directory.name, flush=True)
        measured = trial(binary, N, V, degree, reuse=mode == "reuse", probe=probe, generated=FEEDBACK)
        if probe.stat().st_size != 4 * (9 + N*degree + 23*V) + 8*FEEDBACK:
            raise ValueError("wrong binary comparison size")
        with probe.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        probe.unlink()
        record = [dict(pair=pair, indices=mode, sha256=digest, **r) for r in measured]
        write(directory / "measured.tsv", record)
        rows.extend(record)
    write(root / "results.tsv", rows)
    audit(rows)


if __name__ == "__main__":
    main()
