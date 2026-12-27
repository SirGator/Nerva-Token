"""Cross all training frames with assignments and isolate order and distance."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import shutil
import subprocess
import tempfile

from direct_binding import ANIMALS, check_sentences
from direct_data import read
from direct_signal import measure
from direct_stories import write

GRID = ("crossed", "fixed", "short", "orders", "input", "query")
MASK = {"fixed": 12, "input": 8, "query": 4}


def confusion(examples, mask=0, bits=0):
    """Score only examples with distinct animals. Use fixed token positions."""
    counts = [[0, 0, 0] for _ in range(2)]
    exact = 0
    outcomes = {}
    for i, r in enumerate(examples):
        if i & mask != bits:
            continue
        prompt = r["prompt"].split()
        if bool(i & 8) != (prompt[2] == "Bach") or bool(i & 4) != (prompt[-2] == "Bach"):
            raise ValueError("order bits disagree with the actual words")
        response = r["continuation"].split()
        a, b = [r["target"].split()[k] for k in (0, 6)]
        if a == b or a not in ANIMALS.values() or b not in ANIMALS.values():
            raise ValueError("ambiguous response pair")
        for j, (right, other) in enumerate(((a, b), (b, a))):
            actual = response[j * 6] if j * 6 < len(response) else None
            counts[j][0 if actual == right else 1 if actual == other else 2] += 1
        outcomes[i] = r["continuation"] == r["target"]
        exact += outcomes[i]
    if not outcomes:
        raise ValueError("no samples for this control")
    both = None if mask & 4 else sum(outcomes[i] and outcomes[i ^ 4] for i in outcomes if i & 4 == 0)
    return dict(rows=len(outcomes), exact=exact, both=both,
                first=counts[0], second=counts[1])


def audit(group, scheme, details, prompts):
    stages = ["validation", "familiar", "no-write"] + (["short"] if scheme == "short" else [])
    expected = [("validation", 384 * i) for i in range(4)] + [(s, 1536) for s in stages]
    if [(r["stage"], int(r["updates"])) for r in group] != expected:
        raise ValueError(f"incomplete {scheme}")
    for r in group:
        n = int(r["updates"])
        phase = "Development" if n <= 384 else "Consolidation" if n <= 768 else "FineTuning"
        if (r["phase"] != phase or int(r["train_targets"]) != n * (100 if scheme == "short" else 124)
                or (r["seed"], r["emphasis"], r["vocab"], r["rows"], r["backend"]) !=
                   ("14701", "8", "109", "192", "cpu")
                or any(not 0 <= float(r[k]) < math.inf for k in ("nll", "verb_nll", "train_seconds"))
                or any(not 0 <= int(r[k]) <= 192 for k in ("teacher1", "teacher2"))):
            raise ValueError("inconsistent settings or metrics")
    for r in group[4:]:
        stage = r["stage"]
        rows = details.pop((scheme, stage))
        check_sentences(rows, r, prompts)
        if stage == "short":
            for i, row in enumerate(rows):
                long = prompts["validation", i]
                if row["prompt"].split() != long[:13] + long[19:]:
                    raise ValueError("unexpected short prompt")
        if stage in ("validation", "short"):
            print(scheme, stage, "nll", r["nll"], "verb nll", r["verb_nll"], confusion(rows))
            if scheme in MASK:
                print("trained orders", confusion(rows, MASK[scheme]))
            for bits in (0, 4, 8, 12):
                print("order", bits, confusion(rows, 12, bits))
        else:
            print(scheme, stage, "both", r["both_queries"], "exact", r["exact"])


def report(directory, initial):
    groups, details = defaultdict(list), defaultdict(list)
    for folder in (initial, directory):
        for r in read(folder / "results.tsv"):
            if folder == directory or (r["order"], r["emphasis"]) == ("random", "8"):
                groups[r["order"]].append(r)
        for r in read(folder / "free.tsv"):
            if folder == directory or (r["order"], r["emphasis"]) == ("random", "8"):
                if (r["seed"], r["emphasis"]) != ("14701", "8"):
                    raise ValueError("invalid generation settings")
                details[r["order"], r["stage"]].append(r)
    if set(groups) != {"random", *GRID}:
        raise ValueError("incomplete order grid")
    prompts, starts = {}, set()
    for scheme in ("random", *GRID):
        audit(groups[scheme], scheme, details, prompts)
        r = groups[scheme][0]
        starts.add((r["nll"], r["verb_nll"]))
    if details or len(starts) != 1:
        raise ValueError("unexpected answers or unequal initial loss")
    print("new trials elapsed seconds", sum(float(groups[g][-1]["elapsed_seconds"]) for g in GRID),
          "peak KiB", max(int(groups[g][-1]["peak_rss_kib"]) for g in GRID))


def run(directory, jobs, grid=GRID, periods=None, dynamics=None, courses=None):
    def train(mode):
        path = directory / f"14701-{mode}-8.tsv"
        detail = path.with_suffix(".free")
        command = [directory / "run", "--binding"]
        if dynamics:
            command.extend(["--dynamics", *map(str, dynamics[mode])])
        if periods:
            command.extend(["--period", str(periods[mode])])
        course = courses[mode] if courses else "short-long" if periods else mode
        command += ["14701", course, "8", "validation",
                    detail, path.with_suffix(".nvt")]
        rows = measure(command, path, dict(backend="cpu"))
        return rows, [dict(seed="14701", order=mode, emphasis="8", **r) for r in read(detail)]

    with ThreadPoolExecutor(jobs) as pool:
        records = list(pool.map(train, grid))
    write(directory / "results.tsv", [r for rows, _ in records for r in rows])
    write(directory / "free.tsv", [r for _, rows in records for r in rows])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--report", type=Path)
    opt = parser.parse_args()
    initial = Path(__file__).resolve().parents[1] / "direct-binding"
    if opt.report:
        report(opt.report, initial)
        return
    subprocess.run(["cargo", "build", "--release", "--locked", "--example", "neural_signal",
                    "--features", "checkpoint"], check=True)
    directory = Path(tempfile.mkdtemp(prefix="nerva-cross-"))
    print(directory, flush=True)
    shutil.copy("target/release/examples/neural_signal", directory / "run")
    run(directory, opt.jobs)
    report(directory, initial)


if __name__ == "__main__":
    main()
