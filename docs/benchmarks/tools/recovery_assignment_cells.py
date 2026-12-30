"""Repeat the common-target cell intervention in the trailing-operator grammar."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path

from assistant_run import digest
import dialog_roles
from recovery.assignment_study import BRANCHES, FIRST, PRACTICE, SEEDS, Block
from recovery.behavior import both, state
from recovery.doses import calibration
from recovery.frozen import graph, run
from recovery.paired_cells import STAGES, audit
from recovery.score import answers, panel
from recovery.tasks import WORLDS
from recovery.variable_records import read_block
from recovery.variables import Program
from recovery_cells import KIND, measure
from recovery_cells_check import anatomy, paired_report, stage_outcomes

PROTOCOL = "assignment-common-targets-v1"


def capture(folder, binary, plan, w):
    """Use only the original A validation panel to choose r and f. No new learning."""
    local = folder/f"{w.seed}-{w.mapping}"
    files = {a:state(local,a)[0] for a in STAGES}
    g = graph(binary,files["A"])
    probe = dict(world=asdict(w), plan=asdict(plan), split="test", engine=digest(binary),
                 calibration=calibration(binary,files["A"],w,g),
                 graph_a=g, graph_ab=graph(binary,files["AB"]))
    # The shared selector expects JSON object keys as they occur in the first study.
    probe = json.loads(json.dumps(probe, allow_nan=False))
    result = measure(local,binary,probe,plan=plan)
    cases = both(w,"test")
    probe["results"] = {a:dict(observations=[run(binary,f,cases)]) for a,f in files.items()}
    audit(probe,result,plan=plan)
    print("measured paired cells", w.seed, w.mapping, flush=True)
    return dict(probe=probe, cells=result)


def check(record, engine, plan, w, learning):
    probe, result = record["probe"], record["cells"]
    if (probe["world"] != asdict(w) or probe["engine"] != engine or result["kind"] != KIND
            or set(probe["results"]) != set(STAGES)):
        raise ValueError("unmatched assignment cell study")
    audit(probe,result,plan=plan)
    for stage in STAGES:
        base, = probe["results"][stage]["observations"]
        native = learning[stage][w.mapping]
        if native["final"] != base["sha256"]:
            raise ValueError("baseline checkpoint differs from the training archive")
        observed = answers(base,both(w,"test"))
        for domain in ("A","B"):
            cases = panel(w,domain,"test")
            if domain == "A" or stage == "AB":
                expected = answers(native["observations"][domain+"/test"][-1], cases)
                if observed[:len(cases)] != expected:
                    raise ValueError("different native assignment answers")
            observed = observed[len(cases):]
        if observed:
            raise ValueError("wrong number of questions")
    return anatomy(probe,result)


def block_data(folder, block, *, binary=None, jobs=2):
    parent = block.file(folder,"assign")
    path = block.file(folder,"cells")
    learning = read_block(parent,block.plan,block.seeds,BRANCHES,test=True)
    worlds = [block.plan.world(s,m) for s,m in product(block.seeds,WORLDS)]
    if binary and not path.exists():
        with ThreadPoolExecutor(jobs) as pool:
            rows = list(pool.map(lambda w:capture(folder,binary,block.plan,w), worlds))
        dialog_roles.write(path,dict(protocol=PROTOCOL, parent=digest(parent),
                                     engine=digest(binary), rows=rows))
    data = dialog_roles.read(path)
    if (data["protocol"] != PROTOCOL or data["parent"] != digest(parent)
            or (binary and data["engine"] != digest(binary))):
        raise ValueError("mismatched assignment cell archive")
    cells, pairs = {}, {}
    for w,row in zip(worlds,data["rows"],strict=True):
        item = check(row,data["engine"],block.plan,w,learning[w.seed])
        cells.setdefault(w.seed,{})[w.mapping] = item
        pairs.setdefault(w.seed,{})[w.mapping] = row["cells"]
    return {s:dict(cells=cells[s], stages={a:stage_outcomes(pairs[s],a,world_type=Program)
                                           for a in STAGES}) for s in block.seeds}, data["engine"]


def report(rows):
    if set(rows) != set(SEEDS):
        raise ValueError("need exactly the 24 registered assignment starts")
    return paired_report(rows)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--starts", type=int, choices=FIRST, nargs="+")
    group.add_argument("--practice", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--all", action="store_true", help="print the individual starts as JSON Lines")
    group.add_argument("--report", action="store_true", help="both directions in the full cohort")
    args = parser.parse_args()
    starts = (PRACTICE,) if args.practice else args.starts or FIRST
    if (args.jobs < 1 or len(starts)!=len(set(starts))
            or args.report and (set(starts)!=set(FIRST) or args.binary)
            or args.all and args.binary):
        parser.error("check requested blocks, use --all or --report only on saved probes")
    engines, rows = set(), {}
    for n in starts:
        current, instrument = block_data(args.folder,Block(n),binary=args.binary,jobs=args.jobs)
        engines.add(instrument)
        rows.update(current)
        if not (args.report or args.all):
            print("verified assignment cells", n, flush=True)
    if len(engines)!=1:
        raise ValueError("mixed diagnostic instruments")
    if args.report:
        print(json.dumps(report(rows),allow_nan=False))
    elif args.all:
        for seed,row in sorted(rows.items()):
            print(json.dumps(dict(seed=seed, **row),allow_nan=False))


if __name__ == "__main__":
    main()
