#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."
cargo build --locked --release --example neural_matrix_probe >&2
python3 -B - <<'PY'
import csv
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor


def run(command):
    with tempfile.TemporaryFile(mode="w+") as stream:
        child = subprocess.Popen(command, stdout=stream)
        _, status, usage = os.wait4(child.pid, 0)
        child.returncode = os.waitstatus_to_exitcode(status)
        if child.returncode:
            raise subprocess.CalledProcessError(child.returncode, command)
        stream.seek(0)
        lines = csv.reader(stream, delimiter="\t")
        columns = next(lines)
        return columns, [row + [usage.ru_maxrss] for row in lines]


writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
header = False
with ThreadPoolExecutor(max_workers=6) as pool:
    for history in ([], ["background"]):
        commands = [
            ["target/release/examples/neural_matrix_probe", str(seed), arm, "8192", *history]
            for seed in range(13501, 13504)
            for arm in ("random", "routed")
        ]
        for columns, rows in pool.map(run, commands):
            if not header:
                writer.writerow(columns + ["peak_child_rss_kib"])
                header = True
            writer.writerows(rows)
PY
