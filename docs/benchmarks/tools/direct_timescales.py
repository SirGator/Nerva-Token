"""Audit time scale controls and summarize validation by profile."""
from pathlib import Path
import math
import statistics
import sys

from direct_data import audit, read
from direct_signal import timescales


def report(root):
    path = root / "direct-timescales.tsv"
    rows = audit(path, root / "direct-timescales-free.tsv", timescales(), "validation")
    for row in read(path):
        means = [float(row[k]) for k in ("input_memory", "output_memory", "core_memory")]
        value = (135 * sum(means[:2]) + 730 * means[2]) / 1000
        if not (math.isfinite(value) and math.isfinite(float(row["memory_sd"]))):
            raise ValueError("nonfinite cell memory")
        if row["updates"] == "0":
            initial = 0.3 if row["profile"] in ("shared", "local") else 0.6
            if abs(value - initial) > 1e-6:
                raise ValueError("different initial mean coefficient")
        if row["profile"] != "shared" and abs(float(row["memory"]) - 0.3) > 1e-6:
            raise ValueError("base coefficient changed")
    for corpus in ("stories", "books"):
        def group(profile):
            return sorted([r for r in rows if r["data"] == corpus and r["profile"] == profile],
                          key=lambda r: int(r["seed"]))
        control = group("shared")
        for profile in dict.fromkeys(r["profile"] for r in rows):
            g = group(profile)
            def mean(key):
                return statistics.mean(float(r[key]) for r in g)
            def total(key):
                return sum(int(r[key]) for r in g)
            print(corpus, profile, f'nll={mean("nll"):.6f}', f'hits={total("hits")}', end=" ")
            if corpus == "stories":
                gains = [r["valid_pairs"] - c["valid_pairs"] for r, c in zip(g, control)]
                qualifies = min(gains) >= 0 and sum(gains) >= 5 and total("pairs") >= 84
                print(f'pairs={total("pairs")} valid_pairs={total("valid_pairs")} gains={gains}',
                      "middles", [r["middles"] for r in g], end=" ")
            else:
                gains = [float(c["nll"]) - float(r["nll"]) for r, c in zip(g, control)]
                qualifies = min(gains) > 0 and statistics.mean(gains) >= 0.02
                print("gains", [round(x, 4) for x in gains], end=" ")
            print("coefficients", [round(mean(k), 5) for k in
                  ("input_memory", "output_memory", "core_memory", "memory_sd")], "candidate", qualifies)


if __name__ == "__main__":
    report(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1])
