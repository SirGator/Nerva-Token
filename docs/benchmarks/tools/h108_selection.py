"""Audit matched contact counts and test the registered selection contrast."""
from collections import defaultdict
from pathlib import Path
from statistics import mean
import sys

from direct_data import audit, read
from direct_signal import endpoints
from h108_report import check_budgets


def check_counts(groups):
    for (_, _, arm), run in groups.items():
        edits = arm != "oja"
        for r in run:
            n = int(r["updates"])
            # Install after the batch. Each of the next 16 batches uses
            # all previously installed contacts for its 352 ticks.
            added = [16 if u <= 256 else 8 for u in range(16, min(n, 512) + 1, 16)] if edits else []
            expected = sum(added)
            exposure = sum((n - i * 16) * count for i, count in enumerate(added, 1))
            receivers, largest = int(r["receivers"]), int(r["max_received"])
            if (int(r["forward_contacts"]) != (n * 16000 + exposure) * 352
                    or int(r["formed"]) != expected or int(r["surviving"]) != expected
                    or receivers * largest < expected or receivers > min(135, expected)
                    or largest > len(added) or largest + receivers > expected + 1):
                raise ValueError(f"unmatched budgets or impossible recipient counts for {arm} at {n}")


def report(root):
    results = root / "h108-selection.tsv"
    final = audit(results, root / "h108-selection-free.tsv", endpoints(), "validation")
    stages = check_budgets(read(results))
    check_counts(stages)
    for corpus in ("books", "stories"):
        arms = defaultdict(dict)
        for row in final:
            if row["data"] == corpus:
                arms[row["development"]][row["seed"]] = row
        print(corpus)
        for name, group in arms.items():
            runs = list(group.values())
            losses = [mean(float(stages[corpus, s, name][i]["nll"]) for s in group) for i in [1, 2, 3]]
            print(name, "nll", *[f"{v:.6f}" for v in losses], end=" ")
            for key in ("receivers", "max_received", "train_seconds", "hits", "verbs", "pairs", "valid_pairs"):
                if runs[0].get(key, "NA") != "NA":
                    values = [float(r[key]) for r in runs]
                    total = mean(values) if key in ("receivers", "max_received", "train_seconds") else sum(values)
                    print(f"{key}={total:.6g}", end=" ")
            print()
        delta = [float(r["nll"]) - float(arms["formation"][seed]["nll"])
                 for seed, r in arms["random"].items()]
        pairs = sum(arms["formation"][seed].get("valid_pairs", 0) - row.get("valid_pairs", 0)
                    for seed, row in arms["random"].items())
        wins = sum(d > 0 for d in delta)
        passed = mean(delta) >= 0.010 and wins >= 4 and pairs >= 0
        print("formation gains", *[f"{v:.6f}" for v in delta], "mean", mean(delta),
              "wins", wins, "extra valid pairs", pairs, "criterion", passed)
    print("Elapsed seconds summed per process", sum(float(r["elapsed_seconds"]) for r in final),
          "max RSS KiB", max(int(r["peak_rss_kib"]) for r in final))


if __name__ == "__main__":
    report(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1])
