"""Reconcile observer and native paths before attributing numerical drift."""
import argparse
import csv
import gzip
from collections import Counter
from itertools import product, islice
from math import isfinite
from pathlib import Path

from direct_local_continuity import target
from direct_local_live import ROOT as LIVE, TEST, SHORT, cases
from direct_local_pairing import collect, read, winner
from direct_local_series import vector
from direct_local_switch import PREFIX

ROOT = Path(__file__).resolve().parents[1] / "direct-local-drift"
ARM = "damped", "off", "weak", "blind"
CMD = [(*PREFIX, "drift", 0, d) for d in (0, 1)]
COMPARE = ("native", 0, 1), ("replay", 2, 1), ("ulp", 0, 3), ("replay_cpu", 0, 2)


def archive():
    previous = {}
    with gzip.open(LIVE / "results.tsv.gz", "rt") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if int(r["seed"]) == TEST.start and r["arm"] in ("local", "cuda") and int(r["index"]) < SHORT:
                previous[int(r["shift"]), r["arm"], int(r["index"])] = (vector(r["logits"]), vector(r["after"]))
    return previous


def delta(x, y):
    return max(abs(a-b) for a, b in zip(x, y, strict=True))


def report(root):
    previous = archive()
    rows = read(root, CMD)
    order = list(islice(cases(TEST.start), SHORT))
    for d, name in product(range(2), ARM):
        first, maxima, count = {}, Counter(), Counter()
        for t in range(1, SHORT*16+1):
            n, offset = divmod(t-1, 16)
            c = order[n]
            y, end = target(c, d)
            r = next(rows)
            key = int(r["shift"]), r["profile"], int(r["tick"]), int(r["input"])
            assert key == (d, name, t, (c//2, 2+c%2, y, end)[offset//4])
            out = [vector(r[x+"_out"]) for x in ("cpu", "gpu", "replay", "ulp")]
            assert int(r["trace_slots"]) > 0
            for field in ("clock_diff", "ulp_clock_diff", "gpu_events", "cpu_events"):
                num = int(r[field])
                assert 0 <= num <= 256
                if num:
                    first.setdefault(field, t)
                count[field] += num
            assert abs(int(r["cpu_events"])-int(r["gpu_events"])) <= int(r["clock_diff"])
            if "clock_diff" not in first:
                assert float(r["replay_cpu"]) == 0 and out[0] == out[2]
            for field, a, b in COMPARE:
                h = float(r[field])
                assert 0 <= h <= 2 and delta(out[a], out[b]) <= 8*h + 1e-6
                if h > 1e-5:
                    first.setdefault(field, t)
                maxima[field] = max(maxima[field], h)
                if offset in (7, 11):
                    maxima[field+"_out"] = max(maxima[field+"_out"], delta(out[a], out[b]))
            if offset in (7, 11):
                pos = int(offset == 11)
                if name == "damped":
                    for j, arm in enumerate(("local", "cuda")):
                        assert out[j] == previous[d, arm, n][pos], (d, arm, n, pos)
                for j, z in enumerate(out):
                    count[j] += winner(z) == (y, end)[pos]
            assert bool(r["last_traces"]) == (t == SHORT*16)
        last = tuple(map(float, r["last_traces"].split(",")))
        assert len(last) == 4 and all(isfinite(x) and 0 <= x <= 1.8 for x in last)
        if name == "off":
            assert not any(last) and maxima["replay_cpu"] == 0
        print(d, name, "events CPU/GPU, differing, ULP", count["cpu_events"], count["gpu_events"],
              count["clock_diff"], count["ulp_clock_diff"], "first", first.get("clock_diff", "-"),
              "correct", [count[i] for i in range(4)])
        for (field, _, _), v in zip(COMPARE, last):
            print(field, first.get(field, "-"), f"{maxima[field]:.7g}", f"{maxima[field+'_out']:.7g}", f"{v:.7g}")
    assert next(rows, None) is None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--report", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.collect:
        collect(args.collect, CMD, 1)
    report(args.collect or args.report)
