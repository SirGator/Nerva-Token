"""Reproduce the local direct-port experiment or audit its recorded decisions."""
import argparse
import csv
import gzip
import lzma
import math
import os
import subprocess
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "direct-local-pairing"
EXAMPLE = Path("target/release/examples/neural_signal")
DEV = range(15601, 15606)
TEST = range(15606, 15626)
ARMS = ("local", "random", "independent", "block-e", "block-i", "no-write")
WORDS = ("Hunde Katzen Pferde Schafe Kühe Wölfe Frösche Mäuse bellen miauen wiehern "
         "blöken muhen heulen quaken piepsen können .").split()
SETTINGS = tuple(product((1, 2, 3), (0.003, 0.01, 0.03), (16, 64, 256)))


def execute(command):
    """Linux per-process figures, with stderr left visible for failed runs."""
    with tempfile.TemporaryFile() as output:
        start = time.monotonic()
        with subprocess.Popen(list(map(str, command)), stdout=output) as child:
            _, status, usage = os.wait4(child.pid, 0)
            child.returncode = os.waitstatus_to_exitcode(status)
            if child.returncode:
                raise subprocess.CalledProcessError(child.returncode, command)
        elapsed = time.monotonic() - start
        output.seek(0)
        data = output.read().decode()
    resource = dict(command=" ".join(map(str, command[1:])), seconds=f"{elapsed:.6f}",
                    cpu_seconds=f"{usage.ru_utime + usage.ru_stime:.6f}",
                    peak_rss_kib=usage.ru_maxrss)
    return data, resource


def collect(path, commands, jobs):
    path.mkdir(parents=True, exist_ok=False)
    resources = []
    header = None
    with ThreadPoolExecutor(jobs) as pool, (path / "results.tsv.gz").open("xb") as f, \
            gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as g:
        for data, resource in pool.map(execute, commands):
            first, body = data.split("\n", 1)
            if not header:
                header = first
                g.write((header + "\n").encode())
            if first != header or not body.endswith("\n"):
                raise ValueError("inconsistent results")
            g.write(body.encode())
            resources.append(resource)
    with (path / "resources.tsv").open("x") as f:
        writer = csv.DictWriter(f, fieldnames=resources[0], delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(resources)


def read(path, commands):
    with (path / "resources.tsv").open() as f:
        resources = list(csv.DictReader(f, delimiter="\t"))
    expected = [" ".join(map(str, command[1:])) for command in commands]
    assert [r["command"] for r in resources] == expected
    assert all(0 < float(r[k]) < math.inf for r in resources
               for k in ("cpu_seconds", "seconds", "peak_rss_kib"))
    print(path.name, len(resources), "processes",
          round(sum(float(r["cpu_seconds"]) for r in resources), 3), "CPU s",
          max(int(r["peak_rss_kib"]) for r in resources), "peak KiB")
    files = [(file, decoder) for file, decoder in
             ((path / "results.tsv.gz", gzip.open), (path / "results.tsv.xz", lzma.open))
             if file.is_file()]
    if len(files) != 1:
        raise ValueError(f"{path}: expected one results archive")
    file, decoder = files[0]
    with decoder(file, "rt") as f:
        yield from csv.DictReader(f, delimiter="\t")


def winner(values):
    top = max(values)
    return values.index(top) if values.count(top) == 1 else len(values)


def verify(row):
    """Reconstruct every teacher-forced decision from the 54 archived logits."""
    k = int(row["row"])
    target = 8 + (k + int(row["shift"])) % 8
    assert 0 <= k < 8 and WORDS[k] == row["noun"]
    assert int(row["target"]) == target and WORDS[target] == row["word"]
    raw = list(map(float, row["logits"].split(",")))
    assert len(raw) == 54 and all(map(math.isfinite, raw))
    modal, verb, stop = (winner(raw[i:i + 18]) for i in range(0, 54, 18))
    assert [modal, verb, stop] == [int(row[j]) for j in ("modal", "verb", "stop")]
    m, v, p, a, b = [int(row[j]) for j in ("free_m", "free_v", "free_p", "after_v", "after_p")]
    assert all(0 <= v <= 18 for v in (m, v, p, a, b))
    assert m == modal and a == verb
    assert m != 16 or (v, p) == (a, b)
    assert a != target or b == stop
    assert a != 18 or b == 18
    assert m != 18 or v == 18
    assert v != 18 or p == 18
    e, i, le, li = (int(row[k]) for k in ("e", "i", "live_e", "live_i"))
    assert 0 <= le <= e and 0 <= li <= i and e + i <= 18 * 16
    logits = raw[18:36]
    nll = math.log(math.fsum(map(math.exp, logits))) - logits[target]
    return (a == target and b == 17, verb == target, (m, v, p) == (16, target, 17),
            nll, modal == 16, stop == 17, winner(logits[8:16]) == target - 8)


def key(row):
    return int(row["gain"]), float(row["rate"]), int(row["epoch"])


def development(path, jobs):
    commands = [(EXAMPLE, "--local-pairing", s, g, r, 0, "grid")
                for s, g, r in product(DEV, (1, 2, 3), (0.003, 0.01, 0.03))]
    if jobs:
        collect(path, commands, jobs)
    metrics = defaultdict(list)
    seen = set()
    for row in read(path, commands):
        assert row["arm"] == "local" and row["shift"] == "0"
        identity = int(row["seed"]), key(row), int(row["row"])
        assert identity not in seen
        seen.add(identity)
        metrics[key(row)].append(verify(row))
    assert seen == set(product(DEV, SETTINGS, range(8)))

    def rank(k):
        free, verb, full, nll, *_ = map(math.fsum, zip(*metrics[k]))
        gain, rate, epoch = k
        return -free, -verb, -full, nll / len(metrics[k]), epoch, gain, rate

    best = min(metrics, key=rank)
    print("gain rate epochs / 40 free2 verb free3 verb-NLL modal stop within-verbs")
    for k in sorted(metrics, key=rank):
        print(*k, *summarize(metrics[k]))
    return best


def summarize(rows):
    free, verb, full, nll, modal, stop, restricted = map(math.fsum, zip(*rows))
    return int(free), int(verb), int(full), round(nll / len(rows), 6), int(modal), int(stop), int(restricted)


def confirmation(path, selection, jobs):
    gain, rate, epoch = selection
    commands = [(EXAMPLE, "--local-pairing", s, gain, rate, shift, epoch)
                for s, shift in product(TEST, (0, 3))]
    if jobs:
        collect(path, commands, jobs)
    metrics, edges, activations = {}, {}, {}
    for row in read(path, commands):
        assert key(row) == selection
        group = row["arm"], int(row["seed"]), int(row["shift"])
        identity = *group, int(row["row"])
        assert identity not in metrics
        metrics[identity] = verify(row)
        if row["arm"] in ("local", "no-write"):
            activations[identity] = tuple(map(float, row["logits"].split(",")))
        counts = tuple(int(row[x]) for x in ("e", "i", "live_e", "live_i"))
        assert edges.setdefault(group, counts) == counts
    assert set(metrics) == set(product(ARMS, TEST, (0, 3), range(8)))
    for s, shift in product(TEST, (0, 3)):
        for arm in ("block-e", "block-i", "no-write"):
            assert edges[arm, s, shift] == edges["local", s, shift]
        assert edges["local", s, shift][:2] == edges["random", s, shift][:2]
    print("arm / 320 free2 verb free3 verb-NLL modal stop within-verbs / 160 both2 both3 / mean E I live-E live-I")
    paired = {}
    for arm in ARMS:
        singles = [v for k, v in metrics.items() if k[0] == arm]
        both = [[sum(all(metrics[arm, s, shift, k][metric] for shift in (0, 3))
                     for k in range(8)) for s in TEST] for metric in (0, 2)]
        counts = [v for k, v in edges.items() if k[0] == arm]
        print(arm, *summarize(singles), *map(sum, both),
              *(round(sum(x) / len(counts), 2) for x in zip(*counts)))
        paired[arm] = both[0]
    for arm in ARMS[1:]:
        diff = [a - b for a, b in zip(paired["local"], paired[arm])]
        print("local vs", arm, "delta", sum(diff), "wins/ties/losses",
              sum(d > 0 for d in diff), diff.count(0), sum(d < 0 for d in diff))
    raw = [(v, 8 + (k + shift) % 8) for (a, _, shift, k), v in activations.items() if a == "local"]
    print("Premature verbs", sum(8 <= winner(v[:18]) < 16 for v, _ in raw))
    print("First modal, target verb logits",
          *(round(sum(v[j if j else target] for v, target in raw) / len(raw), 5) for j in (16, None)))
    print("Rows with changed logits without trace updates",
          sum(v != activations["no-write", s, shift, k]
              for (a, s, shift, k), v in activations.items() if a == "local"))
    result = sum(paired["local"])
    print("criterion", result >= 128 and result - sum(paired["random"]) >= 40)
    return paired


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path, help="new directory for running the experiment")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    base = args.collect or ROOT
    jobs = args.jobs if args.collect else None
    selected = development(base / "development", jobs)
    confirmation(base / "confirmation", selected, jobs)


if __name__ == "__main__":
    main()
