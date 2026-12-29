"""Switch to a positive source cutoff at the handoff to joint language training."""
import argparse
import csv
import gzip
from ctypes import c_float
from itertools import product
from pathlib import Path
from statistics import mean

import direct_local_current as current
import direct_local_retrain as retrain
from direct_local_retrain_current import same_intervention
from direct_local_polarity_books import SEEDS, TEST, STEPS, GRAPH, STRATEGY, lib
from direct_data import read
from direct_stories import write

cross = retrain.cross
ROOT = cross.ROOT.with_name("direct-local-cutoff")
ARMS = ("both", *retrain.ARMS)
TASKS = tuple(product(SEEDS, ARMS))
CUTOFF = 0.5 + 2.**-24


def collect(directory, books):
    binary = retrain.prepare(directory, books)

    def evaluate(seed, arm, replay=False):
        name = "replay" if replay else f"{seed}-{arm}"
        output = directory / (name + ".tsv")
        archive = output.with_suffix(".nvt")
        routing = [] if replay else ["--cutoff", "0", "0.5", str(CUTOFF)]
        cmd = [binary, "--library", "--cross", arm, *routing, "--passes", "1", "16", "--cuda-reuse",
               "0", "128", "16", str(seed), *map(str, GRAPH), STRATEGY, "test", books, archive]
        records = lib.measure(cmd, output, archive)
        write(output.with_suffix(".meta"), records)
        return records

    retrain.check_replay(evaluate(*retrain.REPLAY, replay=True))
    output = []
    for i, seed in enumerate(SEEDS):
        j = i % len(ARMS)
        for arm in ARMS[j:] + ARMS[:j]:
            output.extend(evaluate(seed, arm))
    write(directory / "results.tsv", output)
    cross.pack(directory / "channels.tsv.gz", (dict(seed=s, arm=a, **r) for s, a in TASKS
                                              for r in read(directory / f"{s}-{a}.channels")))


def check_setting(r):
    if (float(r["source_bias"]) != 0. or float(r["source_gain"]) != .5
            or c_float(float(r["source_cutoff"])).value != CUTOFF):
        raise ValueError("not the specified positive transfer")


def original():
    history, formation = cross.growth(cross.ROOT, SEEDS)
    refs = cross.validate(read(cross.ROOT / "results.tsv"), SEEDS, formation)
    held = read(retrain.ROOT / "results.tsv")
    restored = cross.validate(held, SEEDS, formation, projections=retrain.projections(retrain.ROOT, history))
    return {k: (refs if k[1] == "both" else restored)[k] for k in TASKS}


def losses(runs):
    nll, accuracy = {}, {}
    for a in ARMS:
        def curve(s, b, step=1024, which="test"):
            return runs[s, a][which, step, b]
        keys = list(product(SEEDS, TEST))
        nll[a] = {(s, b): float(curve(s, b)["nll"]) for s, b in keys}
        accuracy[a] = sum(int(curve(s, b)["hits"]) for s, b in keys) / (11264 * len(keys))
        dev = [mean(float(curve(s, b, k, "validation")["nll"]) for s, b in product(SEEDS, lib.VALID))
               for k in STEPS]
        off = mean(float(curve(s, b, which="no-write")["nll"]) for s, b in keys)
        print(a, lib.fmt(dev), "end", mean(nll[a].values()), "top1", accuracy[a], "no-write", off)
    return nll, accuracy


def channels(directory, refs):
    # Check every selected, removed or reassigned endpoint, including
    # the particular random choices in the two matched controls.
    tables = {}
    for root, tasks in [(cross.ROOT, set(product(SEEDS, ["both"]))),
                        (retrain.ROOT, set(product(SEEDS, retrain.ARMS))),
                        (directory, set(TASKS))]:
        for r in references(root):
            key = int(r["seed"]), r["arm"]
            if key not in tasks:
                continue
            j = int(r["receiver"])
            if root == directory:
                if tables.pop((key, j), None) != r["contacts"]:
                    raise ValueError("different projection before training")
            else:
                tables[key, j] = r["contacts"]
    if tables:
        raise ValueError("missing matched projection")
    for run in refs.values():
        for r in run.values():
            check_setting(r)


def references(root):
    with gzip.open(root / "channels.tsv.gz", "rt") as f:
        yield from csv.DictReader(f, delimiter="\t")


def report(directory):
    if len(bytes.fromhex((directory/"engine.sha256").read_text())) != 32:
        raise ValueError("missing build ID")
    replay = read(directory/"replay.meta")
    retrain.check_replay(replay)
    history, formation = cross.growth(cross.ROOT, SEEDS)
    counts = retrain.projections(directory, history, TASKS)
    curves = cross.validate(read(directory/"results.tsv"), SEEDS, formation, projections=counts)
    channels(directory, curves)
    last = [replay[-1], *(list(r.values())[-1] for r in curves.values())]
    print("seconds incl replay", sum(float(r["elapsed_seconds"]) for r in last),
          "peak KiB", max(int(r["peak_rss_kib"]) for r in last),
          "sampled MiB", max(int(r["sampled_peak_mib"]) for r in last))
    print("bipolar")
    previous, base = losses(original())
    print("positive")
    nll, acc = losses(curves)
    contrasts = [retrain.contrast(nll, acc, a, b)[0]
                 for a, b in [("prune-i", "both"), ("refill-e", "both"), ("prune-i", "prune-e")]]
    change = {a: {k: v - previous[a][k] for k, v in data.items()} for a, data in nll.items()}
    difference = mean(change["both"].values())
    print("loss change", difference, "accuracy change", acc["both"]-base["both"],
          "weakened", difference > .05)
    print("both differences per graph", lib.fmt([mean(change["both"][s, b] for b in TEST) for s in SEEDS]),
          "per book", lib.fmt([mean(change["both"][s, b] for s in SEEDS) for b in TEST]))
    print("interaction")
    contrasts.append(retrain.contrast(change, {a: acc[a]-base[a] for a in ARMS}, "prune-i", "both")[0])
    print("specific", all(contrasts))


def check_sign(r, arm):
    if any(float(r[k]) != 0 for k in ("max_error", "en", "ip")):
        raise ValueError("reversed or incompletely reconstructed current")
    for a in ("drop_ip", "drop_en", "drop_reversed"):
        same_intervention(r, a, "live")
    if arm in ("prune-i", "refill-e"):
        if int(r["inhibitory"]) != 0 or float(r["in"]) != 0:
            raise ValueError("inhibitory current without a contact")
        for a in ("drop_in", "drop_i", "stream_i"):
            same_intervention(r, a, "live")


def currents(directory):
    data = current.audit(directory/"current", root=directory, tasks=TASKS)
    for a in ARMS:
        for r in data[a]:
            check_sign(r, a)
        print(a, "live and I interventions",
              lib.fmt([current.cost(data[a], k) for k in ("live", "drop_i", "stream_i")]),
              "E and I per target", lib.fmt([mean(float(r[k]) for r in data[a]) / 22 for k in ("ep", "in")]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--books", type=Path, default=Path("../../Messungen/token-text/gutenberg-expanded"))
    parser.add_argument("--jobs", type=int, default=4)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--export-dir", type=Path)
    group.add_argument("--report", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.export_dir:
        collect(args.export_dir, args.books)
        current.collect(args.export_dir/"current", args.books, args.export_dir, args.jobs,
                        root=args.export_dir, tasks=TASKS)
    report(args.export_dir or args.report)
    currents(args.export_dir or args.report)
