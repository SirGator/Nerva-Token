"""Eight ordinary ports. Keep all competitors, even on a tie or a repeated letter."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
from itertools import product
import json
import math
from pathlib import Path
import statistics
import subprocess
import time
from types import SimpleNamespace

import assistant_run as engines

SYMBOLS = "ABCDEF12"
LETTERS = SYMBOLS[:6]
HELD = ("AF", "CF", "BC", "BE", "DE", "AD")
LITERAL = ("AB", "CD", "EF")
BALANCED = (*LITERAL, "AC", "AE", "BD", "BF", "CE", "DF")
KINDS = ("literal", "reverse", "balanced")
SEEDS = range(16465, 16470)
SETUPS = [(k, "full") for k in KINDS] + [("balanced", m) for m in ("plain", "gate", "trace", "plastic")]
STEPS = (0, 120, 240, 480)
CUTS = ("intact", "traces_cleared", "cells_cleared", "cleared", "no_writes", "wait6", "wait24")


def orientations(pairs):
    return [s for p in pairs for s in (p, p[::-1])]


def queries():
    return [x+y+suffix for x, y, suffix in product(LETTERS, LETTERS, ("", "1", "2"))]


def slots(steps):
    for step in steps:
        for cut in CUTS if step == steps[-1] else CUTS[:1]:
            for q in queries():
                if cut == "intact" or len(q) == 3:
                    yield step, cut, q


def curves(path):
    with path.open() as f:
        return [{k: (v if k == "phase" else float(v) if k in ("loss", "seconds") else int(v))
                 for k, v in row.items()} for row in csv.DictReader(f, delimiter="\t")]


def read_outputs(path, steps):
    observations = []
    with path.open() as f:
        reader = csv.reader(f, delimiter="\t")
        assert next(reader) == ["update", "cut", "x", "y", "cue", *SYMBOLS]
        for (step, cut, query), row in zip(slots(steps), reader, strict=True):
            suffix = "0" if len(query) == 2 else query[2]
            assert row[:5] == [str(step), cut, str(LETTERS.index(query[0])), str(LETTERS.index(query[1])), suffix]
            observations.append(list(map(float, row[5:])))
    return observations


def index(run, steps=STEPS):
    tables = defaultdict(dict)
    for (step, cut, q), z in zip(slots(steps), run["scores"], strict=True):
        assert len(z) == 8 and all(map(math.isfinite, z))
        tables[step, cut][q] = z
    return dict(tables)


def winner(z):
    best = max(z)
    return SYMBOLS[z.index(best)] if z.count(best) == 1 else "-"


def replay(binary, checkpoint, scores):
    # The normal autoregressive interface gets the prefix only.
    cases = [SimpleNamespace(key=q, prompt=q, limit=1) for q in queries()]
    opts = SimpleNamespace(plain=True, device=None, binary=binary, checkpoint=checkpoint, label="roles")
    data = engines.direct(opts, cases)
    records = data.pop("records")
    for record in records:
        q = record["prompt"]
        assert record["stop"] == "length" and record["prompt_tokens"] == len(q)
        assert record["text"] == SYMBOLS[record["ids"][0]]
        assert scores[q][record["ids"][0]] == max(scores[q])
    data["generated"] = "".join(row["text"] for row in records)
    return data


def execute(root, binary, seed, kind, mode, steps=STEPS, extra=()):
    path = root / f"{kind}-{mode}-{seed}"
    cmd = ["roles", str(seed), kind, mode, *extra]
    started = time.monotonic()
    with subprocess.Popen([binary, *cmd, path]) as proc:
        costs = engines.finish(proc, started)
    run = dict(seed=seed, kind=kind, mode=mode, command=cmd, costs=costs,
               curve=curves(path / "training.tsv"),
               scores=read_outputs(path / "outputs.tsv", steps))
    tables = index(run, steps)
    run["replay"] = [replay(binary, path / f"step-{s}.nvt", tables[s, "intact"]) for s in steps[1:]]
    return run


def controls(run, steps=STEPS):
    tables = index(run, steps)
    end = steps[-1]
    cleared = tables[end, "cleared"]
    for q, z in cleared.items():
        assert z == cleared["AA" + q[-1]]
        if run["mode"] in ("plain", "gate"):
            assert tables[end, "no_writes"][q] == tables[end, "intact"][q]
            assert tables[end, "traces_cleared"][q] == tables[end, "intact"][q]
            assert tables[end, "cells_cleared"][q] == z
    for s, replayed in zip(steps[1:], run["replay"], strict=True):
        for q, letter in zip(queries(), replayed["generated"], strict=True):
            z = tables[s, "intact"][q]
            assert z[SYMBOLS.index(letter)] == max(z)
    return tables


def validate(data):
    assert [(r["kind"], r["mode"], r["seed"]) for r in data["runs"]] == [
        (*setup, seed) for setup in SETUPS for seed in SEEDS]
    initial = {}
    for run in data["runs"]:
        mode, seed = run["mode"], run["seed"]
        tables = controls(run)
        if mode in ("full", "plastic"):
            first = tables[0, "intact"]
            assert first == initial.setdefault(seed, first)
        for step, row in zip(range(30, 481, 30), run["curve"], strict=True):
            assert row["update"] == step and row["targets"] == 12*step
            assert row["transitions"] == 24*step + 12*max(0, step-120)
            assert row["phase"] == ("Development" if step <= 120 else "Consolidation" if step <= 240 else "FineTuning")
            assert math.isfinite(row["loss"]) and row["loss"] >= 0
            assert row["cells"] == 48 + row["born"]
            assert row["edges"] == 400 + 2*row["born"] + row["formed"] - row["pruned"]
            if mode != "plastic":
                assert (row["born"], row["formed"], row["pruned"]) == (0, 0, 0)


def train(root, binary, jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(execute, root, binary, seed, kind, mode)
                   for kind, mode in SETUPS for seed in SEEDS]
        return dict(version=1, engine=engines.digest(binary), runs=[f.result() for f in futures])


def write(path, data):
    raw = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    with path.open("xb") as f:
        f.write(gzip.compress(raw, mtime=0))


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def signed_gaps(scores, pair):
    """Four target-minus-other logits with one fixed sign convention."""
    assert pair[0] != pair[1]
    return [scores[q + suffix][LETTERS.index(q[i])] - scores[q + suffix][LETTERS.index(q[1-i])]
            for q in (pair, pair[::-1]) for i, suffix in enumerate("12")]


def evaluate(scores, pairs=HELD):
    ordered = orientations(pairs)
    candidates = [(q, i, winner(scores[q + str(i+1)])) for q in ordered for i in (0, 1)]
    switches = [sum(winner(scores[q + str(i+1)]) == q[i] for i in (0, 1)) for q in ordered]
    correct = [s + t for s, t in zip(switches[::2], switches[1::2], strict=True)]
    gaps = [signed_gaps(scores, p) for p in pairs]
    mixed = list(map(sum, gaps))
    assert all((n != 4 or min(g) > 0) for n, g in zip(correct, gaps, strict=True))
    return dict(first=sum(w == q[0] and i == 0 for q, i, w in candidates),
                second=sum(w == q[1] and i == 1 for q, i, w in candidates),
                strict=sum(correct), both=switches.count(2), complete=correct.count(4),
                same=sum(winner(scores[q+"1"]) == winner(scores[q+"2"]) != "-" for q in ordered),
                outside=sum(w not in q for q, _, w in candidates),
                positive=sum(m > 0 for m in mixed), pair_only=sum(min(g) > 0 for g in gaps),
                mean_J=statistics.mean(mixed))


def group(runs, kind, mode):
    return [r for r in runs if (r["kind"], r["mode"]) == (kind, mode)]


def combine(rows):
    return {k: (statistics.mean(r[k] for r in rows) if k == "mean_J" else sum(r[k] for r in rows))
            for k in rows[0]}


def cases(results, prompts):
    return " ".join(q+"="+str(sum(winner(z[q]) == q[0 if len(q)==2 else int(q[2])-1] for z in results))
                    for q in prompts)


def describe(data):
    validate(data)
    for k, mode in SETUPS:
        runs = group(data["runs"], k, mode)
        tables = [index(r) for r in runs]
        known = BALANCED if k == "balanced" else LITERAL
        print(k, mode, "loss", round(statistics.mean(r["curve"][-1]["loss"] for r in runs), 5))
        for step in STEPS:
            rows = [t[step, "intact"] for t in tables]
            uncued = [sum(winner(z[q]) == q[0] for q in orientations(HELD)) for z in rows]
            each = [evaluate(z) for z in rows]
            train = [evaluate(z, known) for z in rows]
            print(step, "first", uncued, "held", combine(each), "4/4", [r["complete"] for r in each],
                  "seenBothOrders", combine(train)["strict"], combine(train)["complete"])
            if step == 120:
                print(cases(rows, ("FA", "BE", "DC")))
            if step == 480:
                print(cases(rows, ("AB1", "AB2", "FC1", "FC2")),
                      "same-letter", sum(winner(z[x+x+c]) == x for z in rows for x in LETTERS for c in "12"))
        for cut in CUTS[1:]:
            print(cut, combine([evaluate(t[480, cut]) for t in tables]))
    print("costs", sum(r["costs"]["cpu_s"] for r in data["runs"]),
          max(r["costs"]["peak_rss_kib"] for r in data["runs"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--train", type=Path)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--jobs", type=int, default=5)
    args = parser.parse_args()
    if args.train:
        if not args.binary or args.archive.exists():
            parser.error("specify --binary and a fresh destination")
        data = train(args.train, args.binary, args.jobs)
        validate(data)
        write(args.archive, data)
    describe(read(args.archive))


if __name__ == "__main__":
    main()
