"""Compare longer B curricula after the very same A checkpoints on development starts only."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from itertools import product
import json
from pathlib import Path
import shutil

from assistant_run import digest
import dialog_roles
from recovery.experiment import VERSION, run_graph
from recovery.tasks import WORLDS
from recovery.variable_records import read_block
from recovery_variables import ARMS, DEVELOPMENT, PLAN
from recovery_variables_check import validation

PILOT = "variables-development.json.gz"
DOSES = (16,24)


def import_parent(source, folder, original):
    """Reuse the actual training state, including the original binding and optimizer history."""
    last = f"epoch-{PLAN.epochs:06}.nvs"
    for filename,expected in (("model.nvt",original["final"]),
                              ("saves/"+last,original["snapshots"][last])):
        src, dest = source/filename,folder/filename
        if digest(src)!=expected:
            raise ValueError(f"unverified source {src}")
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():
            with dest.open("xb") as target, src.open("rb") as stream:
                shutil.copyfileobj(stream,target)
        if digest(dest)!=expected:
            raise ValueError(f"bad parent copy {dest}")


def measure(root, binary, parents, plan, jobs):
    folder = root/f"dose-{plan.b_passes}"
    base = root/PILOT
    names = ("AB",)
    path = root/f"variables-b{plan.b_passes}.json.gz"
    if not path.exists():
        with ThreadPoolExecutor(jobs) as pool:
            futures = []
            for s,m in product(DEVELOPMENT,WORLDS):
                graph = f"{s}-{m}"
                p = parents[s]["A"][m]
                if digest(binary)!=p["engine"]:
                    raise ValueError("use the pilot training binary")
                import_parent(root/graph/"A",folder/graph/"A",p)
                futures.append(pool.submit(run_graph,folder,binary,plan,s,m,names,False))
            runs = [f.result() for f in futures]
        dialog_roles.write(path,dict(version=VERSION,plan=asdict(plan),seeds=DEVELOPMENT,
                                     arms=names,test=False,runs=runs,pilot=digest(base)))
    return path


def joined(path, plan, pilot, parents, *, deep=False):
    if dialog_roles.read(path)["pilot"]!=digest(pilot):
        raise ValueError("different pilot archive")
    rows = read_block(path,plan,DEVELOPMENT,("AB",),test=False,deep=deep,parents=parents)
    return {s:dict(A=parents[s]["A"],AB=r["AB"]) for s,r in rows.items()}


def summarize(rows, passes):
    outcomes = {}
    for seed, row in rows.items():
        v = validation(row)
        outcomes[seed] = dict(acquired=v["acquired"], learned=v["learned_b"], loss=v["loss"],
                              after=v["after"], b=v["b"],
                              retained={t:y["items"]["rate"] for t,y in v["changes"].items()})
    joint = sum(d["acquired"] and d["learned"] and d["loss"] for d in outcomes.values())
    return dict(passes=passes, joint=joint, outcomes=outcomes)


def selection(series):
    if tuple(x["passes"] for x in series)!=(8,*DOSES):
        raise ValueError("report all three durations in order")
    return next((x["passes"] for x in series[1:] if x["joint"]>=2),None)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--binary", type=Path, help="run both longer conditions on local A models")
    parser.add_argument("--deep", action="store_true")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if args.jobs<1:
        parser.error("jobs must be positive")
    pilot = args.folder/PILOT
    parents = read_block(pilot,PLAN,DEVELOPMENT,ARMS,test=False,deep=args.deep)
    data = [summarize(parents,PLAN.b_passes)]
    for passes in DOSES:
        plan = replace(PLAN,b_passes=passes)
        path = args.folder/f"variables-b{passes}.json.gz"
        if args.binary:
            measure(args.folder,args.binary,parents,plan,args.jobs)
        rows = joined(path,plan,pilot,parents,deep=args.deep)
        data.append(summarize(rows,passes))
    print(json.dumps(dict(comparisons=data,additional=selection(data)),allow_nan=False))


if __name__=="__main__":
    main()
