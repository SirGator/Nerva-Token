"""Vary fixed positive source gain and activation on exactly the same learned inputs."""
import argparse
import csv
from ctypes import c_float
import gzip
import hashlib
from itertools import product
import math
from pathlib import Path
from statistics import mean

from direct_local_positive import ROUTING, cross, cutoff
from direct_local_polarity_books import GRAPH, STRATEGY, STEPS, TEST, lib, read, write

ROOT = lib.ROOT / "direct-local-response"
GRID = tuple(product((.125, .5, 1.25, 2.), (0., .008, .032, .125)))
REFERENCE = (.5, 0.)


def plan(winner):
    if winner is None:
        return GRID, range(16429, 16432), "validation", lib.VALID
    if winner not in GRID or winner == REFERENCE:
        raise ValueError("missing or invalid selection")
    return (REFERENCE, winner), range(16432, 16440), "test", TEST


def threshold(gain, activation):
    return c_float(1/(1+math.exp(-gain*activation)) if activation else .50000006).value


def routing(setting):
    return "--cutoff", "0", str(setting[0]), str(threshold(*setting))


def collect(directory, books, jobs, winner=None):
    collect_grid(directory, books, jobs, plan(winner), GRID, routing)


def collect_grid(directory, books, jobs, parameters, grid, flags):
    settings, seeds, split, _ = parameters
    cross.verify_files(books, split == "test")
    cross.prepare(directory, books, jobs, routing=ROUTING, seeds=seeds)
    _, formation = cross.growth(directory, seeds)
    binary = directory / "neural_signal"
    rows = []
    for index, seed in enumerate(seeds):
        if hashlib.sha256((directory/f"{seed}.growth").read_bytes()).hexdigest() != formation[seed]["sha256"]:
            raise ValueError("unexpected growth schedule")
        order = settings[index:] + settings[:index] if len(settings) > 2 else settings[::1-2*(index%2)]
        for setting in order:
            name = f"{seed}-{grid.index(setting)}"
            path, archive = directory / f"{name}.tsv", directory / f"{name}.nvt"
            cmd = [binary, "--library", "--cross", "both", *flags(setting), "--passes", "1", "16",
                   "--cuda-reuse", "0", "128", "16", str(seed), *map(str, GRAPH), STRATEGY, split, books, archive]
            rec = [dict(variant=grid.index(setting), **r) for r in lib.measure(cmd, path, archive)]
            write(path.with_suffix(".meta"), rec)
            rows.extend(rec)
    write(directory/"results.tsv", rows)
    cross.pack(directory/"channels.tsv.gz",
               (dict(seed=s, variant=grid.index(v), **r) for s,v in product(seeds,settings)
                for r in read(directory/f"{s}-{grid.index(v)}.channels")))


def check_contacts(rows, history, variants):
    keys = set(product(history, variants))
    for r in rows:
        k = int(r["seed"]), int(r["receiver"])
        pair = k, int(r["variant"])
        if pair not in keys:
            raise ValueError(f"unknown or duplicate contact row {pair}")
        keys.remove(pair)
        start = 32001+(k[1]-135)*80
        expected = {start+i: x for i, (_, x, _, _) in enumerate(history[k])}
        if cross.parse_contacts(dict(r, arm="both")) != expected:
            raise ValueError(f"changed partner or starting weight {pair}")
    if keys:
        raise ValueError("missing contact rows")


def curves_at(directory, settings, seeds, held, *, grid=GRID, response=lambda v: v):
    if len(bytes.fromhex((directory/"engine.sha256").read_text())) != 32:
        raise ValueError("invalid binary hash")
    history, counts = cross.growth(directory, seeds)
    for r in counts.values():
        cutoff.check_setting(r)
    variants = {grid.index(v): response(v) for v in settings}
    with gzip.open(directory/"channels.tsv.gz","rt") as f:
        check_contacts(csv.DictReader(f, delimiter="\t"), history, variants)
    rows = read(directory/"results.tsv")
    for r in rows:
        j = int(r["variant"])
        if (j not in variants or r["arm"] != "both" or float(r["source_bias"]) != 0
                or float(r["source_gain"]) != variants[j][0]
                or c_float(float(r["source_cutoff"])).value != threshold(*variants[j])):
            raise ValueError(f"unexpected source response {j}")
    # Reuse the full cold-start, trajectory, phase and resource audit, with
    # the variant as the row key rather than the (constant) topology arm.
    projections = {(s,j):int(counts[s]["edges"]) for s,j in product(seeds,variants)}
    curves = cross.validate([dict(r,arm=int(r["variant"])) for r in rows], seeds, counts,
                            projections=projections, held=held)
    last = [c[("validation",1024,lib.VALID[0])] for c in curves.values()]
    print("seconds formation", sum(float(c["elapsed_seconds"]) for c in counts.values()),
          "formation RSS KiB", max(int(c["peak_rss_kib"]) for c in counts.values()),
          "training processes", sum(float(r["elapsed_seconds"]) for r in last),
          "RSS KiB", max(int(r["peak_rss_kib"]) for r in last),
          "observed MiB", max(int(r["sampled_peak_mib"]) for r in last))
    return curves


def choose(scores, seeds, books):
    chosen = min(scores, key=lambda v: (mean(scores[v].values()), v[1], v[0]))
    differences = [mean(scores[REFERENCE][s,b] - scores[chosen][s,b] for b in books) for s in seeds]
    return chosen, differences


def report(directory, winner=None):
    settings, seeds, stage, books = plan(winner)
    curves = curves_at(directory, settings, seeds, TEST if winner else ())
    values = {}
    for v in settings:
        def curve(s, b, step=1024, group=stage):
            return curves[s,GRID.index(v)][group,step,b]
        dev = [mean(float(curve(s, b, k, "validation")["nll"]) for s,b in product(seeds,lib.VALID)) for k in STEPS]
        pairs = list(product(seeds, books))
        values[v] = {(s,b):float(curve(s,b)["nll"]) for s,b in pairs}
        hits = sum(int(curve(s,b)["hits"]) for s,b in pairs)
        count = sum(int(curve(s,b)["scored"]) for s,b in pairs)
        times = mean(float(curve(s,books[0])["train_seconds"]) for s in seeds)
        off = mean(float(curve(s,b,group="no-write")["nll"]) for s,b in pairs) if winner else None
        print(v, lib.fmt(dev), stage, f"{mean(values[v].values()):.8f}", hits, f"{hits/count:.4%}",
              "off",off, "joint s", f"{times:.3f}")
    if not winner:
        chosen, diffs = choose(values, seeds, books)
        ok = mean(diffs) >= .01 and min(diffs)>0
        print("selected", chosen, "improvement",mean(diffs),lib.fmt(diffs),"advance",ok)
        return chosen if ok else None
    diff = {k: v - values[winner][k] for k,v in values[REFERENCE].items()}
    by_seed = [mean(diff[s,b] for b in books) for s in seeds]
    by_book = [mean(diff[s,b] for s in seeds) for b in books]
    print("held improvement", mean(by_seed), "graph", lib.fmt(by_seed), "book",lib.fmt(by_book),
          "confirmed", mean(by_seed)>=.01 and sum(x>0 for x in by_seed)>=6 and sum(x>0 for x in by_book)>=3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--books", type=Path, default=Path("../../Messungen/token-text/gutenberg-expanded"))
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--selection", type=Path, help="directory with the completed selection for a new confirmation")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--export-dir", type=Path)
    group.add_argument("--report", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.export_dir:
        winner = report(args.selection) if args.selection else None
        if args.selection and winner is None:
            parser.error("selection did not meet its threshold")
        collect(args.export_dir.resolve(), args.books, args.jobs, winner)
        report(args.export_dir,winner)
    else:
        winner = report(args.report/"selection")
        if winner is not None:
            report(args.report/"confirmation",winner)
