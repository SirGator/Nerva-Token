"""Feed unseen orders to saved direct word models through the public stream command."""
import argparse
import csv
import gzip
import io
import os
import subprocess
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from math import exp
from pathlib import Path
from statistics import mean

from direct_local_continuity import target
from direct_local_distribution import nll
from direct_local_pairing import EXAMPLE, execute
from direct_local_series import vector
from direct_local_switch import FACTOR, PREFIX, SWAPS

ROOT = Path(__file__).resolve().parents[1] / "direct-local-live"
TEST = range(15934, 15954)
CPU = ("local", "reference", "random", "block-e", "block-i",
       "core-e", "core-i", "feedback", *SWAPS)
LONG, SHORT = 8192, 256
MASK = (1 << 64) - 1
WORDS = ("weiß", "schwarz", "gleich", "anders", ".")


def cases(seed):
    state = 900000 + seed
    for _ in range(LONG):
        state = (state + 0x9e3779b97f4a7c15) & MASK
        z = (state ^ state >> 30) * 0xbf58476d1ce4e5b9 & MASK
        z = (z ^ z >> 27) * 0x94d049bb133111eb & MASK
        yield (z ^ z >> 31) >> 62


def trials():
    yield from product(TEST, range(2), CPU)
    yield from product([TEST.start], range(2), ["cuda"])


def input_text(order):
    return "".join(f"{WORDS[c//2]} {WORDS[2+c%2]}\n" for c in order).encode()


def stimulus(root, key):
    s, d, arm = key
    name = "local" if arm in ("reference", "cuda") else arm
    graph = root / f"{s}-{d}" / f"{name}.nvt"
    device = ["--device", "0"] if arm == "cuda" else []
    profile = "reference" if arm == "reference" else "damped"
    cmd = [EXAMPLE, *device, "--stream-words", graph, profile, "2", "--logits"]
    order = list(cases(s))[:LONG if arm in ("local", "cuda") else SHORT]
    with tempfile.TemporaryFile() as prompt, tempfile.TemporaryFile() as output:
        prompt.write(input_text(order))
        prompt.seek(0)
        start = time.monotonic()
        with subprocess.Popen(cmd, stdin=prompt, stdout=output) as child:
            _, status, usage = os.wait4(child.pid, 0)
            child.returncode = os.waitstatus_to_exitcode(status)
            if child.returncode:
                raise subprocess.CalledProcessError(child.returncode, cmd)
        elapsed = time.monotonic()-start
        output.seek(0)
        trace = io.StringIO()
        records = csv.DictReader(io.TextIOWrapper(output), delimiter="\t")
        for n, c in enumerate(order):
            pair = [next(records) for _ in range(2)]
            for j, r in enumerate(pair):
                assert tuple(map(int, (r["line"], r["position"], r["ticks"]))) == (n, j, 16*n+12+4*j)
            a, b = pair
            trace.write(f"{s}\t{d}\t{arm}\t{n}\t{c}\t{a['token']}\t{b['token']}\t{b['ticks']}\t"
                        f"{a['logits']}\t{b['logits']}\n")
        assert next(records, None) is None
        return trace.getvalue(), (*key, len(order), graph.stat().st_size, elapsed,
                                   usage.ru_utime+usage.ru_stime, usage.ru_maxrss)


def collect(root, jobs):
    root.mkdir(exist_ok=False, parents=True)
    records = []

    def export(key):
        s, d = key
        out, r = execute([*PREFIX, "export-stream", s, d, root / f"{s}-{d}"])
        assert not out
        return s, d, "export", 0, 0, r["seconds"], r["cpu_seconds"], r["peak_rss_kib"]

    with ThreadPoolExecutor(jobs) as pool:
        records.extend(pool.map(export, product(TEST, (0, 1))))
        print("saved models", len(records), flush=True)
        with (root / "results.tsv.gz").open("xb") as f, gzip.GzipFile(
                filename="", fileobj=f, mode="wb", mtime=0) as g:
            g.write(b"seed\tshift\tarm\tindex\tcase\tcolor\tstop\tticks\tlogits\tafter\n")

            def add(measurement):
                trace, row = measurement
                records.append(row)
                g.write(trace.encode())
                if row[2] in ("local", "cuda"):
                    print(*row, flush=True)

            for item in pool.map(lambda key: stimulus(root, key), product(TEST, (0, 1), CPU)):
                add(item)
            for d in (0, 1):
                add(stimulus(root, (TEST.start, d, "cuda")))
    with (root / "resources.tsv").open("x") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow("seed shift arm count file_bytes seconds cpu_seconds peak_rss_kib".split())
        writer.writerows(records)


def decision(z, token):
    # The driver feeds back the last maximum on a tie. A tie still fails the test.
    peak = max(z)
    assert token == max(i for i, x in enumerate(z) if x == peak)
    return z.count(peak) == 1


def audit(rows):
    by_graph = {}
    saved, deviation, first_diff = {}, [0., 0.], [None, None]
    for s, d, arm in trials():
        totals = Counter()
        for n, c in enumerate(cases(s)):
            if n == SHORT and arm not in ("local", "cuda"):
                break
            r = next(rows)
            key = int(r["seed"]), int(r["shift"]), r["arm"], int(r["index"]), int(r["case"])
            assert key == (s, d, arm, n, c) and int(r["ticks"]) == (n+1)*16
            u, v = map(int, (r["color"], r["stop"]))
            x, z = vector(r["logits"]), vector(r["after"])
            a, b = decision(x, u), decision(z, v)
            y = target(c, d)[0]
            correct = a and b and u == y and v == 4
            totals["full"] += correct
            totals["color"] += a and u == y
            totals["point"] += b and v == 4
            totals["tied"] += not (a and b)
            totals[n//(LONG//4)] += correct
            if n < SHORT:
                totals["short"] += correct
                totals["color_p"] += exp(-nll(x, y, FACTOR))/SHORT
            if s == TEST.start and arm == "local":
                saved[d, n] = (u, v, x, z)
            if arm == "cuda" and first_diff[d] is None:
                first, second, left, right = saved[d, n]
                for pos, (token, old, logits, ref) in enumerate(((u, first, x, left),
                                                                  (v, second, z, right))):
                    deviation[d] = max(deviation[d], *(abs(a-b) for a, b in zip(logits, ref)))
                    if token != old:
                        first_diff[d] = n, pos
                        break
        by_graph[s, d, arm] = totals
    assert next(rows, None) is None
    return by_graph, deviation, first_diff


def report(path):
    with gzip.open(path / "results.tsv.gz", "rt") as f:
        scores, deviation, first = audit(csv.DictReader(f, delimiter="\t"))
    print("short words: arm correct (both) avg P(color) ties")
    p = {}
    for arm in CPU:
        runs = [scores[s, d, arm] for s, d in product(TEST, range(2))]
        p[arm] = [mean(scores[s, d, arm]["color_p"] for d in range(2)) for s in TEST]
        print(arm, sum(r["short"] for r in runs), round(mean(p[arm]), 7),
              sum(r["tied"] for r in runs) if arm != "local" else "(ties in long report)")
    diffs = [a-mean(b) for a, b in zip(p["local"], zip(*(p[k] for k in SWAPS)))]
    wins = sum(d > 0 for d in diffs)
    print("identity", mean(diffs), wins, mean(diffs) >= .03 and wins >= 14)
    all_ok = sum(all(scores[s, d, "local"]["full"] == LONG for d in range(2)) for s in TEST)
    total = sum((scores[s, d, "local"] for s, d in product(TEST, range(2))), Counter())
    print("long", dict(total), all_ok, all_ok >= 16)
    for d in (0, 1):
        print("cuda", d, dict(scores[TEST.start, d, "cuda"]), deviation[d], first[d])
    with (path / "resources.tsv").open() as f:
        root = list(csv.DictReader(f, delimiter="\t"))
    keys = list(product(TEST, range(2), ["export"])) + list(trials())
    for r, k in zip(root, keys, strict=True):
        assert (int(r["seed"]), int(r["shift"]), r["arm"]) == k
        assert int(r["count"]) == (LONG if k[2] in ("local", "cuda") else
                                   0 if k[2] == "export" else SHORT)
        assert float(r["seconds"]) > 0 and int(r["peak_rss_kib"]) > 0
        assert int(r["file_bytes"]) > 0 or k[2] == "export"
    print("resources, sum elapsed, sum CPU, highest KiB, tokens/sec, file min to max")
    for group in (("export",), ("local",), CPU[1:], ("cuda",)):
        part = [r for r in root if r["arm"] in group]
        elapsed = sum(float(r["seconds"]) for r in part)
        cpu = sum(float(r["cpu_seconds"]) for r in part)
        peak = max(int(r["peak_rss_kib"]) for r in part)
        sizes = [int(r["file_bytes"]) for r in part]
        tokens = sum(int(r["count"]) * 4 for r in part)
        print(group[0], round(elapsed, 3), round(cpu, 3), peak, round(tokens/elapsed, 2),
              min(sizes), max(sizes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--report", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.collect:
        collect(args.collect, args.jobs)
    report(args.collect or args.report)
