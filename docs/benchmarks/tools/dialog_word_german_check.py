"""Independent starts for interleaving abbreviated and complete answers."""

import argparse
import csv
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import dialog_word_german_stages as stages

g, b, w, r = stages.g, stages.b, stages.w, stages.r
SEEDS = range(16788, 16808)
ARMS = ("alternate", "shuffle", "full")
STEPS = 4896
LAST = (STEPS - 2, STEPS - 1, STEPS)


def examples(seed, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return g.content(seed, "two")


def training(seed, arm, items):
    if arm == "full":
        return g.training(seed, "two", items)
    seq = stages.training(seed, "parallel-2", items)
    if arm == "alternate":
        return seq
    if arm == "shuffle":
        return (
            seq[: STEPS // 2]
            + w.arrange(seq[STEPS // 2 : -2], seed, "answer/matched-tail")
            + seq[-2:]
        )
    raise ValueError(arm)


def settings(seed, arm):
    return g.settings(seed, "two")


def one(root, binary, arm, seed):
    items = examples(seed, arm)
    probes = g.panel(items)
    seq = training(seed, arm, items)
    folder = root / arm / str(seed)
    tail = folder / "tail"
    report = b.run_graph(
        root,
        binary,
        arm,
        seed,
        probes,
        seq,
        settings(seed, arm) + ["--inspect-tail", "2", str(tail)],
        g.EPOCHS,
        g.ALPHABET,
    )
    # The inspection path depends on the host. Retain the option and count,
    # separate from the training parameters, without embedding a local path.
    del report["settings"][-3:]
    with (tail / "updates.tsv").open() as f:
        changes = list(csv.DictReader(f, delimiter="\t"))
    queries = b.questions({"novel": items["novel"]})
    snap = [w.predict(binary, tail / f"step-{k:08}.nvt", queries, g.ALPHABET, wait=1) for k in LAST]
    if snap[-1]["sha256"] != report["final"]:
        raise ValueError("tail differs from final checkpoint")
    report["inspection"] = {"flag": ["--inspect-tail", "2"], "curve": changes, "novel": snap}
    r.write(folder / "measurements.json.gz", report)
    return report


def train(root, binary, jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        fs = [pool.submit(one, root, binary, a, s) for s, a in product(SEEDS, ARMS)]
        return {"version": 1, "engine": w.engines.digest(binary), "runs": [f.result() for f in fs]}


def complete(items, answers):
    return {
        i
        for i, group in enumerate(items["novel"])
        if all(answers[q.prompt] == q.answer for q in group)
    }


def verify_tail(run, items, seq):
    entry = run["inspection"]
    if entry["flag"] != ["--inspect-tail", "2"]:
        raise ValueError("inspection changed")
    for step, curve in zip(LAST[1:], entry["curve"], strict=True):
        if (int(curve["update"]), int(curve["epoch"]), int(curve["targets"])) != (
            step,
            8,
            sum(len(q.answer) for q in seq[step - 1]),
        ):
            raise ValueError("unmatched final update")
    qs = b.questions({"novel": items["novel"]})
    ref = run["observations"][-1]
    result = []
    for k, d in zip(LAST, entry["novel"], strict=True):
        if any(d[t] != ref[t] for t in ("engine_sha256", "options")):
            raise ValueError("changed inference")
        y = w.decode(d, qs, g.ALPHABET)
        if k == STEPS:
            full = w.decode(ref, b.questions(g.panel(items)), g.ALPHABET)
            if d["sha256"] != run["final"] or y != {q.prompt: full[q.prompt] for q in qs}:
                raise ValueError("final probe does not reproduce")
        result.append(complete(items, y))
    return result


def verify(data):
    take = g.verify_study(data, ARMS, examples, training, settings, lambda _: g.VERB, seeds=SEEDS)
    table = {}
    common = {}
    for run in data["runs"]:
        seed, arm = run["seed"], run["arm"]
        items = examples(seed, arm)
        seq = training(seed, arm, items)
        ref = training(seed, "alternate", items)
        if arm != "full":
            if (
                seq[: STEPS // 2] != ref[: STEPS // 2]
                or seq[-2:] != ref[-2:]
                or Counter(seq) != Counter(ref)
            ):
                raise ValueError("different batches")
            hashes = [v["sha256"] for v in run["observations"][:4]]
            if common.setdefault(seed, hashes) != hashes:
                raise ValueError("branches differ before intervention")
        if Counter(q.prompt for batch in seq for q in batch) != Counter(
            q.prompt for batch in ref for q in batch
        ):
            raise ValueError("unmatched questions")
        table[seed, arm] = verify_tail(run, items, seq)
    return take, table


def count(table, control, threshold, step=-1):
    delta = [len(table[s, "alternate"][step]) - len(table[s, control][step]) for s in SEEDS]
    return sum(delta), sum(v >= threshold for v in delta)


def describe(data):
    verified, table = verify(data)
    g.print_metrics(verified, data)
    for s in SEEDS:
        print(s, *(len(group) for k in ARMS for group in table[s, k]))
    for k in ARMS:
        print(
            k,
            "total",
            *(sum(len(table[s, k][j]) for s in SEEDS) for j in range(3)),
            "intersection",
            sum(len(set.intersection(*table[s, k])) for s in SEEDS),
            "reliable",
            sum(len(table[s, k][-1]) >= 106 for s in SEEDS),
        )
    diff, wins = count(table, "shuffle", 1)
    margin, stable = count(table, "full", -13)
    print("primary", diff, wins, diff >= 264 and wins >= 14)
    print("secondary", margin, stable, margin >= -132 and stable >= 16)
    records = [q for run in data["runs"] for q in run["inspection"]["novel"]]
    print("tail cpu,KiB", sum(q["cpu_s"] for q in records), max(q["peak_rss_kib"] for q in records))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=5)
    args = cli.parse_args()
    if args.train:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(args.archive, train(args.train, args.binary, args.jobs))
    describe(r.read(args.archive))
