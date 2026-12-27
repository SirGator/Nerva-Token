"""Audit the fixed-budget data comparison, independently of training."""
from collections import defaultdict
from itertools import product
from pathlib import Path
import csv
import math
import statistics
import sys

VOLUMES = ("256", "1024", "2048")
KEY = ("data", "seed", "gain", "temperature", "lr", "bias")


def volumes():
    for n in VOLUMES:
        for gain, temp, lr in product(["1", "2"], ["0.08", "0.125"], ["0.004", "0.008"]):
            yield ("stories", "13501", gain, temp, lr, "cell", "validation", "broad", n)
        for layout, bias, (gain, temp) in product(["seed", "broad"], ["shared", "cell"],
                                                  [("1", "0.125"), ("3", "0.02")]):
            yield ("books", "13501", gain, temp, "0.004", bias, "validation", layout, n)


def read(path):
    with path.open() as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def key(row, split):
    parts = (*[row[k] for k in KEY], split, row["layout"], row["train_rows"])
    return (*parts, *(row[k] for k in ("profile", "development", "backend") if k in row))


def audit(results, free, configs, split):
    expected = {"-".join(k) for k in configs}
    trials, logs = defaultdict(list), defaultdict(list)
    for row in read(results):
        trials["-".join(key(row, split))].append(row)
    for item in read(free) if free is not None else ():
        logs[item["run"]].append(item)
    if set(trials) != expected or set(logs) != {k for k in expected if k.startswith("stories-")}:
        raise ValueError("unexpected runs or incomplete grid")
    prompts = {}
    out = []
    for name, run in trials.items():
        stages = [("validation", n) for n in (0, 256, 512, 1024)]
        if split in ("fresh", "book-test"):
            stages.extend([("test", 1024), ("no-write", 1024)])
        if [(r["stage"], int(r["updates"])) for r in run] != stages:
            raise ValueError("incomplete trial")
        for r in run:
            n = 64 if r["stage"] == "validation" else (128 if r["data"] == "stories" else 256)
            if split == "book-test" and r["stage"] != "validation":
                n = 512
            if (not math.isfinite(float(r["nll"])) or int(r["scored"]) != n * 22
                    or int(r["train_targets"]) != int(r["updates"]) * 88):
                raise ValueError("invalid trial loss or budget")
        row = dict(run[3 if split == "validation" else 4])
        if split in ("fresh", "book-test"):
            row.update(ablated_pairs=run[5]["pairs"], ablated_nll=run[5]["nll"])
        if row["data"] == "stories":
            detail = logs[name]
            size = 64 if split == "validation" else 128
            if len(detail) != size:
                raise ValueError("wrong number of generations")
            for i, d in enumerate(detail):
                if (int(d["row"]) != i or d["split"] != split or d["layout"] != row["layout"]
                        or d["seed"] != row["seed"] or int(d["valid"]) > int(d["correct_verb"])
                        or int(d["valid"]) < int(d["exact"])):
                    raise ValueError("inconsistent free generation")
                prompt = (d["prompt"], d["target_verb"])
                if prompts.setdefault(i, prompt) != prompt:
                    raise ValueError("unmatched prompts")
            pairs = list(zip(detail[::2], detail[1::2]))
            if any(a["prompt"].split()[:-1] != b["prompt"].split()[:-1]
                   or a["target_verb"] == b["target_verb"] for a, b in pairs):
                raise ValueError("broken counterfactual pair")
            def both(field):
                return sum(int(a[field]) * int(b[field]) for a, b in pairs)
            if split == "fresh" and both("correct_verb") != int(row["free_pairs"]):
                raise ValueError("verb counts do not match separate greedy pass")
            row.update(valid_pairs=both("valid"), valid=sum(int(d["valid"]) for d in detail),
                       middles=len({tuple(d["continuation"].split()[1:7])
                                    for d in detail if d["valid"] == "1"}))
        out.append(row)
    if split == "fresh" and len({p[0] for p in prompts.values()}) != len(prompts):
        raise ValueError("duplicate held-out prompt")
    return out


def choose(rows):
    stories = [r for r in rows if r["data"] == "stories"]
    eligible = [r for r in stories if int(r["pairs"]) >= 28]
    def rank(r):
        return (0 if eligible else -int(r["pairs"]), -int(r["valid_pairs"]), float(r["nll"]))
    return {"stories": min(eligible or stories, key=rank),
            "books": min((r for r in rows if r["data"] == "books"), key=lambda r: float(r["nll"]))}


def fresh(results, free):
    best = choose(audit(results, free, volumes(), "validation"))
    for corpus, row in best.items():
        print("Selected", key(row, "validation"), flush=True)
        for n, seed in product(VOLUMES, range(13601, 13604)):
            yield (corpus, str(seed), row["gain"], row["temperature"], row["lr"],
                   row["bias"], "fresh", row["layout"], n)


def report(root):
    results = root / "direct-data-validation.tsv"
    free = root / "direct-data-validation-free.tsv"
    configs = list(fresh(results, free))
    rows = audit(root / "direct-data-test.tsv", root / "direct-data-test-free.tsv", configs, "fresh")
    for corpus, n in product(["stories", "books"], VOLUMES):
        group = [r for r in rows if r["data"] == corpus and r["train_rows"] == n]
        print(corpus, n, end=" ")
        for field in ("nll", "ablated_nll", "hits", "verbs", "pairs", "ablated_pairs",
                      "free_pairs", "valid_pairs", "valid", "free_exact", "middles"):
            if group[0].get(field, "NA") != "NA":
                values = [float(r[field]) for r in group]
                total = statistics.mean(values) if "nll" in field else sum(values)
                print(f"{field}={total:.6g}", end=" ")
        print()


if __name__ == "__main__":
    report(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1])
