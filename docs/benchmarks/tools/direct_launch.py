"""Audit synchronized CUDA timings for all rotations of the row layouts."""
import argparse
from collections import defaultdict
import math
from pathlib import Path
from statistics import median

from direct_data import read


def report(path):
    sizes = {526: 32000, 1000: 16000, 1730: 32000, 10000: 160000}
    data = list(read(path))
    if any(int(r.get("lanes", 1)) > 1 for r in data):
        choices = [(1024, 1)] + [(128, n) for n in (1, 2, 4, 8, 16, 32)]
    else:
        choices = [(t, 1) for t in (1024, 32, 64, 128, 256, 512)]
    records = defaultdict(list)
    seen = set()
    for r in data:
        n, m, turn, order, t, total = (int(r[k]) for k in (
            "neurons", "edges", "round", "order", "threads", "checked_words"))
        layout = (t, int(r.get("lanes", 1)))
        times = tuple(float(r[k]) for k in ("batch_ms", "stream_ms"))
        expected = (89 + 88) * 4 * n + 4 * m + 2 * 88 * 135 + 2 * n + m
        if (sizes.get(n) != m or not 1 <= turn or not 0 <= order < len(choices)
                or layout != choices[(turn + order) % len(choices)] or total != expected
                or (n, turn, layout) in seen or any(not math.isfinite(x) or x <= 0 for x in times)):
            raise ValueError(f"unmatched measurement {r}")
        seen.add((n, turn, layout))
        records[n, layout].append(times)
    rounds = max(r for _, r, _ in seen)
    if rounds % len(choices) or len(seen) != len(sizes) * rounds * len(choices):
        raise ValueError("incomplete rotation")
    for n in sizes:
        for t in choices:
            print(n, *t, *(f"{median(x):.3f}" for x in zip(*records[n, t])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    report(parser.parse_args().table)
