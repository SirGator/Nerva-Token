"""Cross positive transmission and intrinsic learning on the same local partners."""
import argparse
from itertools import product
import math
from pathlib import Path
from statistics import mean

import direct_local_response as base

ROOT = base.lib.ROOT / "direct-local-cell"
GRID = tuple(product((2., 3., 4., 6., 8., 16.), ("sgd", "slow"), ("shared", "adam")))
REFERENCE = GRID[0]
GROUPS = ("input", "core", "output")


def plan(winner):
    if winner is None:
        return GRID, range(16440, 16443), "validation", base.lib.VALID
    if winner not in GRID or winner == REFERENCE:
        raise ValueError("invalid cell choice")
    controls = tuple(dict.fromkeys((REFERENCE, winner, (winner[0], "sgd", "shared"))))
    return controls, range(16443, 16451), "test", base.TEST


def flags(setting):
    return (*base.routing((setting[0], 0.)), "--cells", *setting[1:])


def collect(directory, books, jobs, winner=None):
    base.collect_grid(directory, books, jobs, plan(winner), GRID, flags)


def arrays(setting):
    return int(setting[1] == "slow") + int(setting[2] == "adam")


def audit_cells(setting, rows):
    states = {}
    for r in rows:
        k = int(r["updates"])
        n = 0 if k == 80 else 526 * arrays(setting)
        cell = tuple(float(r[f"{part}_{entry}"]) for part in GROUPS
                     for entry in ("bias_rms", "memory_mean", "memory_rms"))
        if ((r["bias_rule"], r["memory_rule"]) != setting[1:]
                or (int(r["moments"]), int(r["moment_bytes"])) != (n, 24*n)
                or not all(math.isfinite(x) for x in cell)
                or any(x<0 for x in cell[::3]+cell[2::3])
                or states.setdefault(k,cell) != cell):
            raise ValueError(f"inconsistent cell optimizer or measurements {setting}, step {k}")
        if k == 80 and cell != (0., .3000000119, 0.)*3:
            raise ValueError("different initial cell states")
        if setting[2] == "shared" and (len(set(cell[1::3])) != 1 or len(set(cell[2::3])) != 1):
            raise ValueError("shared coefficient differs between groups")
        for avg, rms in zip(cell[1::3], cell[2::3], strict=True):
            if abs(avg-.3) > rms + 1e-7:
                raise ValueError("impossible memory rms")
    return states


def choose(values, hits):
    return min(values, key=lambda a: (mean(values[a].values()), -hits[a], arrays(a), a[0], GRID.index(a)))


def effects(losses, gain):
    a,b,c,d = (losses[s] for s in GRID if s[0] == gain)
    return ((a-c+b-d)/2, (a-b+c-d)/2, a-d, b+c-d-a)


def compare(values, a, b, seeds, books):
    diff = {(s,k): values[a][s,k]-values[b][s,k] for s,k in product(seeds,books)}
    by_seed = [mean(diff[s,k] for k in books) for s in seeds]
    by_book = [mean(diff[s,k] for s in seeds) for k in books]
    print(a, "to", b, "gain", mean(diff.values()), "graph", base.lib.fmt(by_seed),
          "books", base.lib.fmt(by_book))
    return mean(diff.values()), sum(x>0 for x in by_seed), sum(x>0 for x in by_book)


def report(directory, winner=None):
    settings, seeds, stage, books = plan(winner)
    curves = base.curves_at(directory, settings, seeds, base.TEST if winner else (),
                           grid=GRID, response=lambda s: (s[0], 0.))
    values, hits, hashes = {}, {}, set()
    for a in settings:
        rows = {s:curves[s,GRID.index(a)] for s in seeds}
        dev = [mean(float(rows[s]["validation",k,b]["nll"]) for s,b in product(seeds,base.lib.VALID))
               for k in base.STEPS]
        scores = {(s,b):rows[s][stage,1024,b] for s,b in product(seeds,books)}
        values[a] = {key:float(r["nll"]) for key,r in scores.items()}
        hits[a] = sum(int(r["hits"]) for r in scores.values())
        count = sum(int(r["scored"]) for r in scores.values())
        times = mean(float(scores[s,books[0]]["train_seconds"]) for s in seeds)
        cells = []
        for s in seeds:
            digest = scores[s,books[0]]["sha256"]
            if digest in hashes:
                raise ValueError("repeated checkpoint")
            hashes.add(digest)
            cells.append(audit_cells(a,rows[s].values())[1024])
        avg_cell = tuple(map(mean,zip(*cells,strict=True)))
        off = (mean(float(rows[s]["no-write",1024,b]["nll"]) for s,b in scores) if winner else None)
        print(a, base.lib.fmt(dev), stage, f"{mean(values[a].values()):.8f}", hits[a],
              f"{hits[a]/count:.4%}", "off",off, "joint s", f"{times:.3f}",
              "input,core,output (bias RMS, memory mean, shift RMS)",base.lib.fmt(avg_cell))
    if winner is None:
        losses = {a:mean(v.values()) for a,v in values.items()}
        for g in dict.fromkeys(v[0] for v in GRID):
            print("bias, memory, both, interaction", g, base.lib.fmt(effects(losses,g)))
        selected = choose(values, hits)
        gain, wins, _ = compare(values,REFERENCE,selected,seeds,books)
        ok = gain >= .01 and wins == len(seeds)
        print("selected",selected,"advance",ok)
        return selected if ok else None
    gain, wins, votes = compare(values,REFERENCE,winner,seeds,books)
    print("confirmed",gain>=.01 and wins>=6 and votes>=3)
    if len(settings) == 3:
        compare(values,settings[2],winner,seeds,books)
        compare(values,REFERENCE,settings[2],seeds,books)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--books",type=Path, default=Path("../../Messungen/token-text/gutenberg-expanded"))
    parser.add_argument("--jobs",type=int,default=3)
    parser.add_argument("--selection",type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--export-dir",type=Path)
    group.add_argument("--report",type=Path,default=ROOT)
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
