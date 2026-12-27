"""Audit H108 phase budgets, free pairs and matched outcomes from the raw rows."""
from collections import defaultdict
from pathlib import Path
from statistics import mean
import sys

from direct_data import audit, read
from direct_signal import development

STRUCTURE = ("cells", "edges", "births", "removed_cells", "relay_edges", "removed",
             "formed", "surviving", "windows", "observations")


def check_budgets(records):
    starts = {}
    groups = defaultdict(list)
    for row in records:
        groups[row["data"], row["seed"], row["development"]].append(row)
    for (corpus, seed, arm), run in groups.items():
        initial = tuple(run[0][field] for field in ("nll", "hits", "types", "mode_count", "rms"))
        if starts.setdefault((corpus, seed), initial) != initial:
            raise ValueError("unmatched initial states")
        if [r["phase"] for r in run] != ["Development", "Development", "Consolidation", "FineTuning"]:
            raise ValueError("invalid phase sequence")
        relay = arm in ("growth", "full")
        formation = arm not in ("fixed", "growth", "oja")
        for r in run:
            n, contacts = int(r["updates"]), int(r["forward_contacts"])
            cells, edges, births, lost, relays, pruned, new, kept, windows, samples = (
                int(r[k]) for k in STRUCTURE)
            if (cells != 1000 + births - lost or cells > 1064 or relays != 2 * births
                    or edges != 16000 + relays + new - pruned or not 0 <= kept <= new
                    or (not relay and any([births, lost, relays, pruned]))
                    or pruned > min(256, n) + 2 * max(0, min(n, 512) - 256)
                    or windows != (min(n, 512) // 16 if formation else 0)
                    or samples != windows * 352
                    or new > 16 * min(windows, 16) + 8 * max(0, windows - 16)
                    or (not relay and not formation and contacts != n * 352 * 16000)):
                raise ValueError(f"invalid structure or costs for {(corpus, seed, arm, n)}")
        if (run[1]["births"] != run[2]["births"]
                or any(run[2][k] != run[3][k] for k in STRUCTURE)
                or int(run[3]["forward_contacts"]) - int(run[2]["forward_contacts"])
                != int(run[2]["edges"]) * 512 * 352):
            raise ValueError("unexpected structural effects after a phase boundary")
    return groups


def report(results, generations, configs):
    final = audit(results, generations, configs, "validation")
    stages = check_budgets(read(results))
    for corpus in ("books", "stories"):
        arms = defaultdict(list)
        for row in final:
            if row["data"] == corpus:
                arms[row["development"]].append(row)
        print(corpus)
        controls = {r["seed"]: float(r["nll"]) for r in arms["fixed"]}
        for arm, runs in arms.items():
            curves = [stages[corpus, r["seed"], arm] for r in runs]
            losses = [mean(float(r[i]["nll"]) for r in curves) for i in [1, 2, 3]]
            deltas = [controls[r["seed"]] - float(r["nll"]) for r in runs]
            print(arm, "nll", *[f"{v:.6f}" for v in losses],
                  "gains", *[f"{d:.6f}" for d in deltas], "mean", f"{mean(deltas):.6f}",
                  "hits", sum(int(r["hits"]) for r in runs), end=" ")
            if corpus == "stories":
                for key in ("verbs", "pairs", "valid_pairs", "valid", "middles"):
                    print(key, sum(int(r[key]) for r in runs), end=" ")
            print()
            for key in (*STRUCTURE, "forward_contacts", "train_seconds", "peak_rss_kib"):
                numbers = [float(r[key]) for r in runs]
                print(f"{key}={mean(numbers):.8g}[{min(numbers):g},{max(numbers):g}]", end=" ")
            print()
    print("Elapsed seconds summed per process", sum(float(r["elapsed_seconds"]) for r in final))


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
    report(root / "h108.tsv", root / "h108-free.tsv", development())
