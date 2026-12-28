"""Audit intrinsic cell training independently from graph and drive settings."""
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean
import argparse
import math
import tempfile

import direct_drive as drive
from direct_data import read

RULES = ("sgd", "slow", "adam")
GRID = tuple((b, "shared") for b in RULES) + tuple(product(RULES, repeat=2))
BASE = GRID[0]
GROUPS = ("input", "core", "output")


def plan(winner):
    if winner is None:
        return (14831,), GRID
    if winner not in GRID[1:]:
        raise ValueError("unrecognized alternative")
    return (14832, 14833, 14834), (BASE, winner)


def name(seed, arm):
    return f"cells-{seed}-{arm[0]}-{arm[1]}"


def arrays(arm):
    return sum(k in ("slow", "adam") for k in arm)


def assess(losses, hits, winner=None):
    seeds, arms = plan(winner)
    def rank(d):
        return losses[14831, d], -hits[14831, d], arrays(d), GRID.index(d)

    if not winner:
        print("best shared", min(arms[:3], key=rank), "best local", min(arms[3:], key=rank))
    selected = winner or min(arms[1:], key=rank)
    gains = [losses[s, BASE]-losses[s, selected] for s in seeds]
    return selected, gains, min(gains) > 0 and mean(gains) >= .02


def profile(r):
    return (r["bias_rule"], r["memory_rule"])


def audit(directory, winner=None):
    seeds, arms = plan(winner)
    grouped = defaultdict(list)
    for r in read(directory / "results.tsv"):
        grouped[int(r["seed"]), profile(r)].append(r)
    if set(grouped) != set(product(seeds, arms)):
        raise ValueError("missing or duplicate cell profiles")
    hashes, losses, hits, starts, budgets = set(), {}, {}, {}, {}
    elapsed, peak = 0, 0
    for key in product(seeds, arms):
        seed, arm = key
        rows = grouped[key]
        drive.validate(key, rows)
        states = {}
        for r in rows:
            step = int(r["updates"])
            n = 526 * arrays(arm) if step else 0
            values = tuple(float(r[f"{part}_{field}"]) for part in GROUPS
                           for field in ("bias_rms", "memory_mean", "memory_rms"))
            if ((int(r["ticks"]), float(r["temperature"]), int(r["input_gain"])) != drive.BASE
                    or (int(r["moments"]), int(r["moment_bytes"])) != (n, n*24)
                    or budgets.setdefault(seed, r["weight_budget"]) != r["weight_budget"]
                    or not all(math.isfinite(x) for x in values) or states.setdefault(step, values) != values
                    or any(v < 0 for v in values[::3]+values[2::3])):
                raise ValueError("inconsistent property stats")
            if step == 0:
                baseline = (r["nll"], r["hits"], values)
                if (starts.setdefault((seed, r["book"]), baseline) != baseline
                        or any(values[2::3]) or any(values[::3])):
                    raise ValueError("unequal starts")
            if arm[1] == "shared" and len(set(values[1::3])) != 1:
                raise ValueError("shared factor depends on cell type")
        final = rows[-3:]
        r = final[-1]
        if len(bytes.fromhex(r["sha256"])) != 32 or r["sha256"] in hashes:
            raise ValueError("bad or repeated archive")
        hashes.add(r["sha256"])
        losses[key] = mean(float(f["nll"]) for f in final)
        hits[key] = sum(int(f["hits"]) for f in final)
        elapsed += float(r["elapsed_seconds"])
        peak = max(peak, int(r["peak_rss_kib"]))
        print(name(*key), f"{losses[key]:.6f}", hits[key], "moment bytes", r["moment_bytes"],
              "memory", drive.lib.fmt(states[4096][1::3]))
    selected, gains, passed = assess(losses, hits, winner)
    print("seconds", elapsed, "peak KiB", peak)
    print("selected", selected, "gain", drive.lib.fmt(gains), "passed", passed)
    return selected, passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--books", type=Path, default=Path("../../Messungen/token-text/gutenberg-expanded"))
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--replicate", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--report", type=Path)
    group.add_argument("--export-dir", type=Path)
    args = parser.parse_args()
    winner = None
    if args.replicate:
        winner, passed = audit(args.replicate)
        if not passed:
            raise ValueError("insufficient gain for replication")
    if args.report:
        return audit(args.report, winner)
    directory = Path(tempfile.mkdtemp(prefix="nerva-cells-"))
    print(directory, flush=True)
    arms = [(s, name(s, a), ["--cells", *a, "--drive", *map(str, drive.BASE)])
            for s, a in product(*plan(winner))]
    drive.train(directory, args.books, args.export_dir, args.jobs, arms)
    audit(directory, winner)


if __name__ == "__main__":
    main()
