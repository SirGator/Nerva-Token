"""Audit signed, bounded local writes and their CPU/CUDA decision sequences."""
import argparse
from itertools import product, islice
from math import isfinite
from struct import Struct
from pathlib import Path
from statistics import mean, median
from typing import NamedTuple

from direct_local_continuity import target
from direct_local_live import cases
from direct_local_pairing import collect, read, winner
from direct_local_series import vector
from direct_local_switch import PREFIX
from direct_local_traces import trace_rows, margin, GROUPS

ROOT = Path(__file__).resolve().parents[1] / "direct-local-bounds"
DEV = range(15954, 15960)
TEST = range(15960, 15980)
GRID = [f"{g}-{d}" for g, d in product((0, 4, 8, 12), (2, 4, 6, 8, 12, 20))]
OLD = "damped"
F32 = Struct("=5f")


def witness(text):
    # Rust writes shortest round-trip f32 strings but measures distance
    # after exact widening to f64. Restore that precision before subtraction.
    return F32.unpack(F32.pack(*vector(text)))


class Result(NamedTuple):
    cpu: int
    gpu: int
    margin: float
    delta: float
    active: bool
    equal: bool
    strong: int
    changes: int
    peak: float
    clipped: int
    memory: int


def counts(words, order, d):
    assert set(words) <= set("012345")
    assert len(words) == 2*len(order)
    return sum(words[2*i:2*i+2] == f"{target(c,d)[0]}4" for i, c in enumerate(order))


def common_until(a, b):
    # A recorded 5 denotes a tie. The actual choice is unknown in that
    # case, so trajectory comparisons require all decisions to be unique.
    assert len(a) == len(b) and "5" not in a+b
    first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), len(a))
    return first


def evaluate(rows, seeds, arms, length, prefix=None):
    records, start = {}, {}
    dual = length == 8192
    orders = {s: list(islice(cases(s), length)) for s in seeds}
    for s, d, arm in product(seeds, (0, 1), arms):
        cpu = gpu = prev = 0
        equal = True
        best = -1.
        low = float("inf")
        active = False
        key = s, d, arm
        for step in (64, *range(256, length + 1, 256)):
            r = next(rows)
            assert key == (int(r["seed"]), int(r["shift"]), r["profile"])
            assert int(r["step"]) == step and int(r["ticks"]) == 16*step
            if step <= 256:
                start[key, step] = r
                if prefix is not None:
                    assert prefix[key, step] == r
            order = orders[s][prev:step]
            cpu += counts(r["cpu"], order, d)
            example = int(r["example"])
            assert prev <= example < step
            correct = target(orders[s][example], d)[0]
            m = float(r["margin"])
            scores = witness(r["logits"])
            assert winner(scores) == int(r["cpu"][2*(example-prev)])
            assert m == margin(scores, correct)
            low = min(m, low)
            memory = int(r["device_bytes"])
            assert (memory > 0) == dual
            if dual:
                gpu += counts(r["gpu"], order, d)
                common = common_until(r["cpu"], r["gpu"])
                if equal:
                    idx = int(r["position"]) - 2*prev
                    assert 0 <= idx < len(r["cpu"]) and idx <= common
                    left, right = witness(r["left"]), witness(r["right"])
                    err = float(r["delta"])
                    assert err >= 0 and isfinite(err)
                    assert err == max(abs(x-y) for x, y in zip(left, right))
                    for w, v in (("cpu", left), ("gpu", right)):
                        assert winner(v) == int(r[w][idx])
                    best = max(err, best)
                    equal = common == len(r["cpu"])
                else:
                    assert float(r["delta"]) == -1 and not (r["left"] or r["right"])
                assert equal == (r["common"] == "1")
            else:
                assert not r["gpu"] and float(r["delta"]) == -1
            groups = trace_rows(r["traces"], False)
            assert len(groups) == len(GROUPS)
            strong, clipped, changes = [sum(x[i] for x in groups) for i in (3, 4, 5)]
            if step == 256:
                active = strong > 0 and changes > 0
            prev = step
        records[key] = Result(cpu, gpu, low, best, active, equal, strong, changes,
                              max(x[2] for x in groups), clipped, memory)
    assert next(rows, None) is None
    return records, start


def commands(stage, seeds, *args):
    return [(*PREFIX, "bounds", stage, s, d, *args) for s, d in product(seeds, (0, 1))]


def experiment(root, run, stage, seeds, jobs, *args):
    path = root / stage
    commands_for_stage = commands(stage, seeds, *args)
    if run:
        collect(path, commands_for_stage, jobs)
    return read(path, commands_for_stage)


def selection(root, run, jobs):
    screened, prefix = evaluate(experiment(root, run, "screen", DEV, jobs), DEV, GRID, 256)
    eligible = []
    for arm in GRID:
        values = [screened[s, d, arm] for s, d in product(DEV, (0, 1))]
        n = sum(v.active for v in values)
        print("screen", arm, n, sum(v.cpu for v in values), round(max(v.peak for v in values), 6))
        if n == 2*len(DEV):
            eligible.append(arm)
    print("eligible", eligible, flush=True)
    if not eligible:
        raise ValueError("no sufficiently active profile")
    rows = experiment(root, run, "extend", DEV, jobs, ",".join(eligible))
    extended, _ = evaluate(rows, DEV, eligible, 2048, prefix)
    scores = {}
    for arm in eligible:
        g, gap = map(int, arm.split("-"))
        paired = sum(all(extended[s, d, arm].cpu == 2048 for d in (0, 1)) for s in DEV)
        runs = [extended[s, d, arm] for s, d in product(DEV, (0, 1))]
        scores[arm] = paired, sum(r.cpu for r in runs), mean(r.margin for r in runs), g+gap, -g
        print("extend", arm, *scores[arm][:3], round(max(r.peak for r in runs), 6))
    best = max(eligible, key=scores.get)
    print("selected", best, flush=True)
    return best


def test(root, run, arm, jobs):
    trials = experiment(root, run, "test", TEST, jobs, arm, 0)
    data, _ = evaluate(trials, TEST, (arm, OLD), 8192)
    peaks = {}
    for a in (arm, OLD):
        v = [data[s, d, a] for s, d in product(TEST, range(2))]
        peaks[a] = [max(data[s, d, a].delta for d in range(2)) for s in TEST]
        correct = sum(all(data[s, d, a].cpu == data[s, d, a].gpu == 8192 for d in range(2)) for s in TEST)
        same = sum(r.equal for r in v)
        active = sum(r.active for r in v)
        print(a, "total CPU/GPU, graphs, same, active", sum(x.cpu for x in v), sum(x.gpu for x in v),
              correct, same, active, correct >= 16 and active == 40)
        print("median/max, margin", median(peaks[a]), max(peaks[a]), min(x.margin for x in v))
        print("strong, clipped, last changes, peak, max bytes", sum(x.strong for x in v),
              sum(x.clipped for x in v), sum(x.changes for x in v), max(x.peak for x in v),
              max(x.memory for x in v))
    common = [all(data[s, d, a].equal for a, d in product((arm, OLD), (0, 1))) for s in TEST]
    better = sum(ok and x*10 <= y for ok, x, y in zip(common, peaks[arm], peaks[OLD]))
    limited = sum(x <= .001 and all(data[s, d, arm].equal for d in (0, 1))
                  for s, x in zip(TEST, peaks[arm]))
    print("tenfold, limited", better, limited, better >= 14 and limited >= 16)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--report", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--device-jobs", type=int, default=1)
    args = parser.parse_args()
    path = args.collect or args.report
    choice = selection(path, args.collect, args.jobs)
    test(path, args.collect, choice, args.device_jobs)
