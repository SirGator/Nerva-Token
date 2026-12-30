"""Freeze a paired intervention on equal target sets selected solely by A validation."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from assistant_run import digest
import dialog_roles
from recovery.assessment import read_diagnostics
from recovery.behavior import both, state
from recovery.confirmation import PLAN
from recovery.doses import block
from recovery.frozen import run
from recovery.paired_cells import STAGES, activity, audit, calibration_panel, selection
from recovery.tasks import WORLDS, World
from recovery_compile import FIRST

KIND = "paired-cells"


def measure(folder, binary, probe, *, plan=PLAN):
    if digest(binary) != probe["engine"]:
        raise ValueError("use the same instrument for calibration and testing")
    ids, groups = selection(probe, plan=plan)
    w = plan.world(probe["world"]["seed"],probe["world"]["mapping"])
    models = {k:state(folder,k)[0] for k in STAGES}
    validation = calibration_panel(w)
    checks = {role:run(binary, models["A"], validation, opts=block(groups["all-"+role]))
              for role in ids}
    cases = both(w,"test")
    outcomes = {stage:{label:run(binary,file,cases,opts=block(mask)) for label,mask in groups.items()}
                for stage,file in models.items()}
    return dict(engine=probe["engine"], kind=KIND, observations=outcomes, ids=ids, masks=groups,
                checks=checks, plan=probe["plan"], world=probe["world"], split="test")


def extract(folder, result, probe, signals):
    """Keep the original single-precision measurements for r and f, without recalibration."""
    path = folder / "cells-test.npz"
    if digest(path)!=signals["signals_sha256"]:
        raise ValueError("different full activity archive")
    cells = probe["graph_a"]["cells"]
    core = sorted(int(i) for i,cell in cells.items() if cell[0]=="core")
    indices = [list(cells).index(str(i)) for i in core]
    if signals["rows"]!=indices:
        raise ValueError("inconsistent source ordering")
    with np.load(path,allow_pickle=False) as data:
        columns = {}
        for stage in STAGES:
            x = data[stage+"_evaluation"]
            if x.ndim!=2 or x.shape[1]!=len(core):
                raise ValueError("different neural signal width")
            columns[stage] = {k:x[:,core.index(i)].tolist() for k,i in result["ids"].items()}
    return dict(columns=columns, sha256=signals["signals_sha256"],
                questions=signals["observations"]["A"]["evaluation"]["questions"])


def one(root, binary, probe, signals, *, verbose=True):
    w = World(**probe["world"])
    folder = root/f"{w.seed}-{w.mapping}"
    dest = folder/"paired-cells-test.json.gz"
    if not dest.exists():
        data = measure(folder,binary,probe)
        audit(probe,data)
        dialog_roles.write(dest,data)
    result = dialog_roles.read(dest)
    audit(probe,result)
    result["signals"] = extract(folder,result,probe,signals)
    activity(result,signals)
    if verbose:
        print("verified cells",w.seed,w.mapping,flush=True)
    return result


def block_run(root, binary, start, jobs):
    path = root/f"cells-{start}.json.gz"
    seeds = tuple(range(start,start+3))
    table = read_diagnostics([root/f"probes-{start}.json.gz"])
    if tuple(table)!=seeds:
        raise ValueError("different starts")
    if not path.exists():
        with ThreadPoolExecutor(jobs) as pool:
            tasks = [pool.submit(one,root,binary,table[s]["robustness"][m],table[s]["signals"][m])
                     for s,m in product(seeds,WORLDS)]
            records = [t.result() for t in tasks]
        dialog_roles.write(path,dict(version=1,split="test",seeds=seeds,kinds=[KIND],records=records))
    result = read_diagnostics([path])
    if tuple(result)!=seeds:
        raise ValueError("incomplete cell block")
    for seed,m in product(seeds,WORLDS):
        audit(table[seed]["robustness"][m], result[seed][KIND][m])
        activity(result[seed][KIND][m],table[seed]["signals"][m])
    print("verified",path,flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--binary", type=Path, default=Path("target/release/examples/neural_dialog"))
    parser.add_argument("--starts", type=int, nargs="+", choices=FIRST, default=FIRST)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if args.jobs < 1 or len(set(args.starts))!=len(args.starts):
        parser.error("check starts and jobs")
    for start in args.starts:
        block_run(args.folder,args.binary,start,args.jobs)


if __name__=="__main__":
    main()
