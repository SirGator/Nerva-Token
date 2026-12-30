"""Test core groups chosen on confirmations and transferred on opposite instructions."""

import argparse
import math
import struct
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import dialog_word_rule_cells as c

d, r, p = c.d, c.r, c.p
SIZES = (1, 2, 4, 8, 16, 24, 32, 48, 64)
RANDOM = 5


def rank(cells, samples):
    # Only the confirmation branches have a role here. Rank once before
    # looking at any test response or the change-of-role branches.
    diff = Counter()
    for a, b in samples:
        for i, x, y in zip(cells, a, b, strict=True):
            if not all(map(math.isfinite, (x, y))):
                raise ValueError("invalid calibration")
            diff[i] += x - y
    return sorted(cells, key=lambda i: (-abs(diff[i]), i))


def ordered(run, reference, cells):
    if (run["seed"], run["arm"], run["final"]) != (
        reference["seed"],
        reference["arm"],
        reference["sha256"],
    ):
        raise ValueError("wrong calibration graph")
    a = list(d.positions(run["seed"], *d.timing(run)))
    states = {}
    for ((age, names, policy), _, _), z in zip(
        a, p.unpack(reference["neurons"], d.form(run), d.stimulus(a)), strict=True
    ):
        if age == 3 and policy[0] == policy[1]:
            states.setdefault(names, {})[policy[0]] = z[2 * d.N :]
    if len(states) != 6:
        raise ValueError("expected six calibration prefixes")
    return rank(cells, [(g[0], g[1]) for g in states.values()])


def groups(seed, order):
    if len(order) != 64 or len(set(order)) != 64:
        raise ValueError("expected 64 distinct internal cells")
    random = [d.w.arrange(sorted(order), seed, f"order-match/{i}") for i in range(RANDOM)]
    result = {}
    for n in SIZES:
        result["high", n] = order[:n]
        if n != 64:
            result["low", n] = order[-n:]
            for i, control in enumerate(random):
                result[i, n] = control[:n]
    return result


def setup(run, ref, units):
    if (run["seed"], run["arm"], run["final"]) != (units["seed"], units["arm"], units["sha256"]):
        raise ValueError("wrong sweep")
    cells = c.ids(units["cells"], run)
    order = ordered(run, ref, cells)
    tests = groups(run["seed"], order)
    choice = "sets=" + "/".join(",".join(map(str, g)) for g in tests.values())
    return cells, tests, list(c.panel(run, choice))


def measure(record, root, binary):
    run, _ref, _units = record
    _, tests, grid = setup(*record)
    seed = run["seed"]
    path = root / run["arm"] / str(seed) / "model.nvt"
    if d.w.engines.digest(path) != run["final"]:
        raise ValueError("wrong graph")
    labels = c.unit.labels([f"set/{i}" for i in range(len(tests))])
    return dict(
        seed=seed, arm=run["arm"], sha256=run["final"], **c.replay(binary, path, grid, labels)
    )


def study(runs, root, binary, jobs):
    with ThreadPoolExecutor(jobs) as pool:
        return {
            "engine": d.w.engines.digest(binary),
            "runs": list(pool.map(lambda row: measure(row, root, binary), runs)),
        }


def scores(run, ref, units, obs):
    if (run["seed"], run["arm"], run["final"]) != (obs["seed"], obs["arm"], obs["sha256"]):
        raise ValueError("wrong cell group sweep")
    cells, tests, grid = setup(run, ref, units)
    fmt = struct.Struct(f"<{4 + 2 * len(tests)}B")
    votes = p.unpack(obs, fmt, d.stimulus(grid))
    fmt = struct.Struct(f"<{4 + 2 * len(cells)}B")
    individuals = p.unpack(units["probe"], fmt, d.stimulus(c.panel(run)))
    result = {}
    for ((age, _), baseline, _, _), values, single in zip(
        d.aligned(run, ref), votes, individuals, strict=True
    ):
        if values[:4] != single[:4] or max(values) >= d.N:
            raise ValueError("control mismatch")
        acc = result.setdefault(age, Counter())
        acc["seen"] += 1
        if baseline["correct"]:
            acc["correct"] += 1
            acc["whole"] += single[2:4] == single[1::-1]
        for j, (key, group) in enumerate(tests.items(), 2):
            pair = values[2 * j : 2 * j + 2]
            if len(group) in (1, len(cells)):
                old = 1 if len(group) > 1 else 2 + cells.index(group[0])
                if pair != single[2 * old : 2 * old + 2]:
                    raise ValueError("individual or whole-core swap differs")
            if baseline["correct"]:
                acc[key] += pair == single[1::-1]
    return tests, result


def describe(records, audit):
    if len(audit["engine"]) != 64:
        raise ValueError("missing instrument")
    total = Counter()
    print(
        "arm seed age eligible top counts for",
        *SIZES,
        "then least responsive and random mean at eight",
    )
    for record, obs in zip(records, audit["runs"], strict=True):
        tests, out = scores(*record, obs)
        print(obs["arm"], obs["seed"], "first eight", *tests["high", 8])
        for age, cc in out.items():
            total.update(cc)
            print(
                obs["arm"],
                obs["seed"],
                age,
                cc["correct"],
                *(cc["high", i] for i in SIZES),
                cc["low", 8],
                sum(cc[j, 8] for j in range(RANDOM)) / RANDOM,
            )
    print("overall", total["seen"], total["correct"], total["whole"])
    for n in SIZES[:-1]:
        print("size", n, total["high", n], total["low", n], *(total[j, n] for j in range(RANDOM)))
    costs = [a["costs"] for a in audit["runs"]]
    print(
        "CPU-s and peak KiB", sum(a["cpu_s"] for a in costs), max(a["peak_rss_kib"] for a in costs)
    )


def data(folder):
    def read(name):
        return [v for v in r.read(folder / f"{name}.json.gz")["runs"] if v["arm"] in c.COHORT]

    return list(
        zip(read("rule-spacing"), read("rule-spacing-order"), read("rule-cells"), strict=True)
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=3)
    v = cli.parse_args()
    base = data(v.archive.parent)
    if v.root:
        if not v.binary or v.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(v.archive, study(base, v.root, v.binary, v.jobs))
    describe(base, r.read(v.archive))
