"""Positive transmission during local source selection as well as joint training."""
import argparse
from collections import Counter
import csv
import hashlib
from pathlib import Path
from statistics import mean

import direct_local_cutoff as cutoff
import direct_local_polarity_books as cross
from direct_local_polarity_books import SEEDS, TEST, read, write, execute

ROOT = cross.ROOT.with_name("direct-local-positive")
ROUTING = ("--cutoff", "0", "0.5", str(cutoff.CUTOFF))


def check_replay(root):
    [r] = read(root / "replay.tsv")
    reference = read(cross.ROOT / "formation.tsv")[0]
    fields = ("seed", "local_steps", "targets", "edges", "sha256")
    if (any(r[k] != reference[k] for k in fields) or
            not 0 < float(r["seconds"]) <= float(r["elapsed_seconds"]) or
            not float(r["cpu_seconds"]) > 0 or int(r["peak_rss_kib"]) <= 0):
        raise ValueError("signed formation was not reproduced")


def collect(root, books, jobs):
    cross.prepare(root, books, jobs, routing=ROUTING)
    baseline = root / "replay"
    baseline.mkdir()
    raw, meta = execute([root / "neural_signal", "--library", "--plan-sources",
                         SEEDS[0], books, baseline])
    [observed] = csv.DictReader(raw.splitlines(), delimiter="\t")
    digest = hashlib.sha256((baseline/f"{SEEDS[0]}.growth").read_bytes()).hexdigest()
    write(root / "replay.tsv", [dict(**observed, elapsed_seconds=meta["seconds"],
          cpu_seconds=meta["cpu_seconds"], peak_rss_kib=meta["peak_rss_kib"], sha256=digest)])
    check_replay(root)
    _, formation = cross.growth(root, SEEDS)
    for row in formation.values():
        cutoff.check_setting(row)
    cross.collect(root, books, routing=ROUTING)


def anatomy(root):
    check_replay(root)
    prior, _ = cross.growth(cross.ROOT, SEEDS)
    history, counts = cross.growth(root, SEEDS)
    for row in counts.values():
        cutoff.check_setting(row)
    for group, data in [("signed", prior), ("positive", history)]:
        signs = Counter(tag for row in data.values() for _, _, tag, _ in row)
        joint = sum({tag for _, _, tag, _ in row} == {"I", "E"} for row in data.values())
        print(group, "signs", dict(signs), "both signs", joint, "empty", sum(not v for v in data.values()))
        for left in (1, 21, 41, 61):
            print(left, Counter(tag for row in data.values() for t, _, tag, _ in row if left <= t < left+20))
    shared = Counter()
    for k in prior:
        old = {x for _, x, _, _ in prior[k]}
        shared.update(tag for _, x, tag, _ in history[k] if x in old)
    print("unchanged pairs", dict(shared))
    print("replay", read(root / "replay.tsv")[0])


def report(root):
    anatomy(root)
    for row in read(root / "results.tsv"):
        cutoff.check_setting(row)
    cross.audit(root)
    previous = read(cutoff.ROOT / "results.tsv")
    before, _ = cross.growth(cross.ROOT, SEEDS)
    counts = cutoff.retrain.projections(cutoff.ROOT, before, cutoff.TASKS)
    _, formation = cross.growth(cross.ROOT, SEEDS)
    old = cross.validate(previous, SEEDS, formation, projections=counts)
    cutoff.channels(cutoff.ROOT, old)

    nll, acc = {}, {}
    for label, rows in (("early", read(root/"results.tsv")), ("late-cutoff", previous)):
        values = [r for r in rows if r["stage"] == "test" and r["arm"] == "both"]
        nll[label] = {(int(r["seed"]), int(r["book"])):float(r["nll"]) for r in values}
        acc[label] = mean(int(r["hits"])/11264 for r in values)
        if len(values) != len(SEEDS)*len(TEST):
            raise ValueError("missing test set")
    cutoff.retrain.contrast(nll, acc, "early", "late-cutoff")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--books", type=Path, default=Path("../../Messungen/token-text/gutenberg-expanded"))
    parser.add_argument("--jobs", type=int, default=4)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--export-dir", type=Path)
    group.add_argument("--report", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.export_dir:
        collect(args.export_dir.resolve(), args.books, args.jobs)
    report(args.export_dir or args.report)
