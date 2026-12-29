"""Measure resident GPU forward and training across sparse graph sizes."""
from pathlib import Path
import argparse
import csv
import shutil
import subprocess
import tempfile

from direct_data import read
from direct_stories import write

PROBES = [(1000, 135, 16), (100000, 32768, 4), (1000000, 32768, 4)]
DENSE_PROBE = (1000000, 32768, 16)
STAGES = ["build", "device", "Development", "Consolidation", "FineTuning",
          "cpu_prompt", "upload", "cuda_prompt", "cuda_greedy", "reset_and_replay"]


def trial(binary, neurons, vocab, degree, reuse=False, *, probe=None, generated=1024):
    path = binary.parent / f"{neurons}-{degree}.tsv"
    sample = binary.parent / f"{neurons}-{degree}.csv"
    flags = ["--reuse"] if reuse else []
    if probe is not None:
        flags.extend(["--probe", probe])
    with path.open("x") as output, sample.open("x") as handle:
        with subprocess.Popen([binary, *flags, str(neurons), str(vocab), str(degree), "22", str(generated)], stdout=output) as child:
            with subprocess.Popen(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                   "--format=csv,noheader,nounits", "--loop-ms=200"], stdout=handle) as monitor:
                try:
                    code = child.wait()
                finally:
                    monitor.terminate()
            if code:
                raise subprocess.CalledProcessError(code, child.args)
    values = [int(r[1]) for r in csv.reader(sample.open()) if len(r) == 2 and r[0] == str(child.pid)]
    # Only retain the probe's own peak and sample count.
    sample.unlink()
    return [dict(**row, sampled_peak_mib=max(values, default="NA"), samples=len(values)) for row in read(path)]


def check_stream_bytes(rows, *, archive=False):
    """The live graph includes three fixed routing coefficients since a321627."""
    fixed_bytes = set()
    for r in rows:
        if r["stage"] not in STAGES[6:]:
            continue
        n, v, d = (int(r[k]) for k in ("neurons", "vocab", "degree"))
        fixed_bytes.add(int(r["device_bytes"]) - 4 * (10*n + 6*n*d + v))
    if fixed_bytes == {80}:
        return
    if archive and fixed_bytes == {68}:
        print("Archived stream layout without the three routing coefficients")
        return
    raise ValueError(f"unexpected or mixed stream payload: {fixed_bytes}")


def report(rows, probes=PROBES, *, archive=False):
    check_stream_bytes(rows, archive=archive)
    if len(rows) != len(probes) * len(STAGES):
        raise ValueError("unexpected row count")
    for n, v, d in probes:
        group = [r for r in rows if (int(r["neurons"]), int(r["vocab"]), int(r["degree"])) == (n, v, d)]
        if [r["stage"] for r in group] != STAGES:
            raise ValueError("missing stages")
        times = sum(float(r["seconds"]) for r in group[2:5])
        if any(int(r["count"]) != 22 for r in group[2:6] + [group[7], group[9]]):
            raise ValueError("invalid input count")
        if not float(group[7]["max_logit_error"]) <= 2e-5 or int(group[8]["count"]) != 1024:
            raise ValueError("invalid output")
        print(n, "degree", d, "training", 66/times, "input CPU", 22/float(group[5]["seconds"]),
              "CUDA", 22/float(group[7]["seconds"]), "greedy", 1024/float(group[8]["seconds"]),
              "max RSS KiB", group[-1]["peak_rss_kib"], "sampled peak MiB", group[-1]["sampled_peak_mib"],
              "unique", group[8]["generated_types"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--reuse", action="store_true", help="reuse the two sparse adjacencies during training")
    parser.add_argument("--include-degree16", action="store_true",
                        help="also measure 1M cells and 16M edges, needs substantial RAM and VRAM")
    args = parser.parse_args()
    probes = PROBES + ([DENSE_PROBE] if args.include_degree16 else [])
    if args.report:
        report(read(args.report), probes, archive=True)
        return
    if not args.binary:
        subprocess.run(["cargo", "build", "--release", "--locked", "--example", "neural_device",
                        "--features", "cuda,checkpoint"], check=True)
        args.binary = Path("target/release/examples/neural_device")
    directory = Path(tempfile.mkdtemp(prefix="nerva-device-"))
    print(directory, flush=True)
    binary = directory / "run"
    shutil.copy(args.binary, binary)
    rows = []
    for shape in probes:
        print("starting", shape, flush=True)
        rows.extend(trial(binary, *shape, reuse=args.reuse))
    write(directory / "direct-device.tsv", rows)
    report(rows, probes)


if __name__ == "__main__":
    main()
