"""Measure serial and packed inference on identical halting policies and windows."""

import argparse
import csv
import math
from pathlib import Path
import subprocess

from associative_write_fit import SEEDS, TEST
from halting_depth_fit import TARGETS


def measure(binary, model, corpus, backend, cuda_device):
    flags = ["--packed=8"] if backend != "serial" else []
    if backend == "cuda":
        flags.append(f"--cuda-device={cuda_device}")
    output = subprocess.check_output(
        [binary, "--score-halting", model, "48", str(TARGETS), "1.05",
         *flags, *(corpus / name for name in TEST)],
        text=True,
    )
    rows = {}
    for row in csv.DictReader(output.splitlines(), delimiter="\t"):
        document = Path(row["document"]).name
        key = (document, row["policy"])
        loss = float(row["loss"])
        seconds = float(row["seconds"])
        if (key in rows or int(row["targets"]) != TARGETS
                or not math.isfinite(loss) or loss < 0 or not math.isfinite(seconds) or seconds <= 0):
            raise ValueError(f"{model}: invalid packed benchmark row {key}")
        row["document"] = document
        rows[key] = row
    if set(rows) != {(doc, policy) for doc in TEST for policy in ("full", "constant", "adaptive")}:
        raise ValueError(f"{model}: unexpected benchmark grid")
    return rows


def verify(serial, packed):
    if serial.keys() != packed.keys():
        raise ValueError("serial and packed scoring grids differ")
    for key, row in packed.items():
        control = serial[key]
        steps = int(row["iterations"])
        if steps != int(control["iterations"]) or abs(float(row["loss"]) - float(control["loss"])) > 1e-5:
            raise ValueError(f"{key}: execution or loss differs from serial scoring")
        if not (0 < steps and (steps + 7) // 8 <= int(row["packed_iterations"]) <= steps
                and int(row["peak_lanes"]) == 8):
            raise ValueError(f"{key}: invalid packed work counts")
        if int(row["neuron_updates"]) <= steps or int(row["neuron_updates"]) % steps:
            raise ValueError(f"{key}: invalid neuron work counts")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "corpus", "fits", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--cuda-device", type=int)
    args = parser.parse_args()
    if args.cuda_device is not None and args.cuda_device < 0:
        parser.error("--cuda-device must be nonnegative")
    args.binary = args.binary.resolve()
    with args.output.open("x", newline="") as stream:
        fields = ("seed", "round", "backend", "document", "policy", "tolerance", "targets", "loss",
                  "seconds", "iterations", "packed_iterations", "neuron_updates", "peak_lanes")
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t",
                                lineterminator="\n", extrasaction="ignore", restval="-")
        writer.writeheader()
        for seed in SEEDS:
            model = args.fits / f"alternating-{seed}.nt"
            for repeat in range(5):
                backends = ("serial", "packed") if args.cuda_device is None else ("serial", "packed", "cuda")
                order = backends if repeat % 2 == 0 else reversed(backends)
                rows = {backend: measure(args.binary, model, args.corpus, backend, args.cuda_device)
                        for backend in order}
                if "cuda" in rows:
                    work = ("packed_iterations", "neuron_updates", "peak_lanes")
                    for key, row in rows["cuda"].items():
                        if any(row[field] != rows["packed"][key][field] for field in work):
                            raise ValueError(f"{key}: CUDA and CPU packed work differ")
                for backend, results in rows.items():
                    if backend != "serial":
                        verify(rows["serial"], results)
                    for row in results.values():
                        writer.writerow(row | {"seed": seed, "round": repeat + 1, "backend": backend})
                stream.flush()


if __name__ == "__main__":
    main()
