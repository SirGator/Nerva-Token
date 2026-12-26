"""Measure one Linux process per size and mode. Requires the release example."""

import argparse
import csv
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile

SIZES = (256, 1_000, 10_000, 50_000, 100_000, 250_000, 500_000, 1_000_000)
BUILD = "actual_neurons synapses inputs native_head_width build_seconds scale calibration_rms".split()
FORWARD = "tokens ticks forward_seconds writes max_activity last_rms nonzero_traces clipped_traces stream_bytes".split()
HEADER = (
    "mode neurons exit_code peak_rss_kib user_seconds system_seconds".split()
    + BUILD + FORWARD + ["update_tokens", "update_seconds", "after_last_rms"]
)


def read_output(source, mode):
    source.seek(0)
    build = []
    forward = []
    train = []
    after = ""
    for line in source:
        phase, *values = line.rstrip("\n").split("\t")
        if phase == "build" and len(values) == len(BUILD) and not build:
            build = values
        elif phase == "forward" and len(values) == len(FORWARD) and not forward:
            forward = values
        elif phase == "train" and len(values) == 2 and not train:
            train = values
        elif phase == "forward" and len(values) == len(FORWARD) and train and not after:
            after = values[FORWARD.index("last_rms")]
        else:
            raise ValueError(f"unexpected benchmark output {line!r}")
    complete = bool(build and forward and (mode == "forward" or (train and after)))
    if build and forward:
        neurons, synapses = map(int, build[:2])
        tokens, ticks = map(int, forward[:2])
        if synapses != 16 * neurons or ticks != 4 * tokens:
            raise ValueError("unexpected graph degree or number of ticks")
    return complete, (
        (build or [""] * len(BUILD)) + (forward or [""] * len(FORWARD))
        + (train or ["", ""]) + [after]
    )


def measure(binary, mode, size, limit_gib):
    def cap_memory():
        limit = limit_gib * 1024**3
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    command = [str(binary), str(size)]
    if mode == "train":
        command.append("--train")
    with tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as output:
        with subprocess.Popen(command, stdout=output, preexec_fn=cap_memory) as child:
            _, status, usage = os.wait4(child.pid, 0)
            child.returncode = os.waitstatus_to_exitcode(status)
            complete, result = read_output(output, mode)
            if child.returncode == 0:
                if not complete or int(result[0]) != size:
                    raise ValueError(f"incomplete benchmark at size {size} and mode {mode}")
            return [
                mode, size, child.returncode, usage.ru_maxrss,
                f"{usage.ru_utime:.6f}", f"{usage.ru_stime:.6f}",
                *(field or "NA" for field in result),
            ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("forward", "train"))
    parser.add_argument("--sizes", nargs="+", type=int, default=SIZES)
    parser.add_argument("--limit-gib", type=int, default=28)
    parser.add_argument("--binary", type=Path, default=Path("target/release/examples/neuron_scale"))
    args = parser.parse_args()
    if args.limit_gib <= 0 or any(size not in SIZES for size in args.sizes):
        parser.error("use positive memory limit and sizes from the H87 ladder")
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(HEADER)
    sys.stdout.flush()
    for size in args.sizes:
        print(f"{args.mode}: {size:,} neurons", file=sys.stderr, flush=True)
        writer.writerow(measure(args.binary, args.mode, size, args.limit_gib))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
