"""Sample a live CUDA process and its device without restarting the experiment."""

import argparse
import csv
import os
from pathlib import Path
import subprocess
import time


def query(kind, fields):
    output = subprocess.check_output(
        ["nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader,nounits"],
        text=True,
    )
    return [[field.strip() for field in row] for row in csv.reader(output.splitlines())]


def process_stats(pid):
    tail = (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
    if tail[0] == "Z":
        raise ValueError(f"process {pid} has exited")
    ticks = int(tail[11]) + int(tail[12])
    return int(tail[19]), ticks, int(tail[21]) * os.sysconf("SC_PAGE_SIZE")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pid", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--interval", type=float, default=1.0)
    args = parser.parse_args()
    if args.pid <= 0 or args.samples < 2 or not 0 < args.interval <= 60:
        parser.error("provide a live PID, at least two samples and an interval in (0, 60]")
    clock_ticks = os.sysconf("SC_CLK_TCK")
    identity, previous_ticks, _ = process_stats(args.pid)
    started = previous_time = time.monotonic()
    with args.output.open("x", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(("elapsed_seconds", "pid", "cpu_percent_of_one_core", "rss_bytes",
                         "gpu_index", "gpu_util_percent", "gpu_memory_util_percent",
                         "device_used_mib", "device_total_mib", "process_used_mib"))
        for _ in range(args.samples):
            time.sleep(args.interval)
            device = next((row for row in query(
                "gpu", "index,uuid,utilization.gpu,utilization.memory,memory.used,memory.total"
            ) if int(row[0]) == args.gpu), None)
            if device is None:
                raise ValueError(f"GPU index {args.gpu} is unavailable")
            allocations = query("compute-apps", "gpu_uuid,pid,used_gpu_memory")
            current_identity, ticks, rss = process_stats(args.pid)
            if current_identity != identity:
                raise ValueError(f"PID {args.pid} was reused")
            now = time.monotonic()
            cpu = (ticks - previous_ticks) / clock_ticks / (now - previous_time) * 100
            process_vram = next((used for uuid, pid, used in allocations
                                 if uuid == device[1] and pid == str(args.pid)), "")
            writer.writerow((f"{now - started:.3f}", args.pid, f"{cpu:.2f}", rss,
                             device[0], *device[2:], process_vram))
            stream.flush()
            previous_ticks, previous_time = ticks, now


if __name__ == "__main__":
    main()
