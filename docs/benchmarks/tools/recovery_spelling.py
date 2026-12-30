"""Measure single-letter reference changes on frozen models from the two recovery studies."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path

from assistant_run import digest
import dialog_roles
import dialog_word_steps as steps
from recovery import assignment_study
from recovery.confirmation import SOURCES
from recovery.schedule import BATCH
from recovery.score import answers, fields, panel
from recovery.spelling import EXPECTED, calibrate, questions, relation, score
from recovery.tasks import ALPHABET, WORLDS
from recovery_compile import FIRST
from recovery_transfer import parents, store, validate as mixed_validate

PROTOCOL = "98479cf97943e50864a94a3edf0e59b9d68fb30a"
TRAINING = "ae583f6389a89c6a87726f587718945393ca75a8"
BASE = ("C0", "A", "AB", "onlyB", "priorB", "refresh", "refreshBlock",
        *(f"{src}-early-unseen" for src in SOURCES), "AB-early-old")


def arms(variables):
    return BASE + (("AB16",) if variables else ("AB-A", "delayed"))


def origin(name, *, mixed=False):
    if name == "C0":
        return "A", 0
    if mixed and name in ("onlyB", "priorB"):
        return name+"-early-unseen", 0
    return name, -1


def measure(models, binary, world, data, variables):
    graph = f"{world.seed}-{world.mapping}"
    cases = questions(world, "regular")
    outputs = {}
    for name in arms(variables):
        branch, i = origin(name)
        stage = data[branch][world.mapping]
        checksum = stage["exports"][i]
        epoch = 0 if i == 0 else stage["plan_spec"]["epochs"]
        folder = models/"dose-16"/graph/"AB" if name == "AB16" else models/graph/branch
        model = folder/f"{epoch}.nvt"
        if digest(model) != checksum or digest(binary) != stage["engine"]:
            raise ValueError("use the original model and its training binary")
        observation = steps.predict(binary, model, cases, ALPHABET, wait=2)
        if digest(model) != checksum:
            raise ValueError("model changed during spelling test")
        outputs[name] = dict(epoch=epoch, **observation)
    return dict(world=asdict(world), observations=outputs)


def original_answers(world, stage, epoch):
    cases = panel(world, "A", "test")
    obs = stage["observations"]["A/test"][epoch]
    n = len(questions(world,"within"))
    if cases[-n:] != questions(world,"within"):
        raise ValueError("unmatched original spelling test")
    return answers(obs, cases)[-n:]


def validate(raw, plan, data, hashes, variables, mixed):
    if raw["parents"] != hashes or raw["protocol"] != PROTOCOL or raw["variables"] != variables:
        raise ValueError("different spelling sources or protocol")
    loaded, seen = {}, {}
    for (s,m), entry in zip(product(data, WORLDS), raw["runs"], strict=True):
        world = plan.world(s,m)
        if entry["world"] != asdict(world) or tuple(entry["observations"]) != arms(variables):
            raise ValueError("unmatched spelling case or branch")
        for name, obs in entry["observations"].items():
            branch, i = origin(name)
            stage = data[s][branch][m]
            sha = stage["exports"][i]
            epoch = 0 if i == 0 else plan.epochs
            if (obs["epoch"] != epoch or obs["sha256"] != sha or obs["engine_sha256"] != stage["engine"]
                    or obs["options"] != ["raw", "--response-wait", "2"]):
                raise ValueError("changed model or measurement")
            controls = dict(regular=answers(obs, questions(world,"regular")),
                            within=original_answers(world,stage,i))
            if name not in ("refresh", "refreshBlock"):
                other,j = origin(name,mixed=True)
                previous = mixed[s][other][m][j]
                if previous["sha256"] != sha:
                    raise ValueError("different mixed spelling checkpoint")
                controls["mixed"] = answers(previous, questions(world,"mixed"))
            for k, sequence in controls.items():
                if seen.setdefault((sha,k),sequence) != sequence:
                    raise ValueError("unmatched spelling replay")
            updates = int(stage["curve"][-1]["update"]) if epoch else 0
            meta = dict(**obs, update=updates, phase=stage["arm"]["lesson"],
                        learning_phase=stage["curve"][-1]["phase"] if epoch else "initial")
            loaded.setdefault(s,{}).setdefault(name,{})[m] = (meta,controls)
    for s, stages in loaded.items():
        for label in ("C0","onlyB"):
            if stages[label]["12"][0]["sha256"] != stages[label]["21"][0]["sha256"]:
                raise ValueError("control must be independent of world")
    return loaded


def block(folder, start, variables, *, models=None, binary=None, jobs=2):
    if (models is None) != (binary is None) or jobs < 1:
        raise ValueError("provide both model root and training program for a new run")
    plan, rows, branches, hashes = parents(folder, start, variables)
    previous = folder/f"mixed-{start}.json.gz"
    mixed = mixed_validate(dialog_roles.read(previous),plan,rows,branches,hashes)
    hashes[previous.name] = digest(previous)
    path = folder/f"spelling-{start}.json.gz"
    if binary and not path.exists():
        with ThreadPoolExecutor(jobs) as pool:
            jobs_by_world = [pool.submit(measure,models,binary,plan.world(s,m),rows[s],variables)
                             for s,m in product(rows,WORLDS)]
            runs = [future.result() for future in jobs_by_world]
        observation = dict(protocol=PROTOCOL, parents=hashes, variables=variables, runs=runs)
        validate(observation,plan,rows,hashes,variables,mixed)
        store(path,observation)
    data = validate(dialog_roles.read(path),plan,rows,hashes,variables,mixed)
    return plan, data

def cases(plan, seed, m, arm, datum, dataset="regular"):
    obs, controls = datum
    world = plan.world(seed,m)
    for q,y in zip(questions(world,dataset), controls[dataset], strict=True):
        group = [seed, "A", dataset, q.kind, q.left, q.right]
        yield dict(experiment="spelling-assignments" if hasattr(world, "syntax") else "spelling",
                   revision=TRAINING, seed=seed, world=m, arm=arm, phase=obs["phase"],
                   learning_phase=obs["learning_phase"], update=obs["update"],
                   examples=obs["update"]*BATCH, targets=obs["update"]*BATCH*2,
                   epoch=obs["epoch"], checkpoint=obs["sha256"], split=dataset, kind=q.kind,
                   intervention="native", dose=0, relation=relation(q.left,q.right),
                   group=group, id=group+[q.index, m], prompt=q.prompt, target=q.answer, raw=y,
                   practice=seed==assignment_study.PRACTICE, **fields(y,q.answer))


def compile_one(plan, seed, data):
    worlds = {m:plan.world(seed,m) for m in WORLDS}
    for dataset in EXPECTED:
        calibrate(worlds, dataset)
    results, calls = {}, []
    for name,pair in data.items():
        calls.extend(obs for obs,_ in pair.values())
        results[name] = {dataset:score(worlds,dataset,{m:v[1][dataset] for m,v in pair.items()})
                         for dataset in pair["12"][1]}
    return dict(seed=seed, arms=results,
                costs=dict(calls=len(calls), answers=sum(len(v["outputs"])//2 for v in calls),
                           cpu_s=sum(v["cpu_s"] for v in calls), peak=max(v["peak_rss_kib"] for v in calls)))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--variables", action="store_true")
    parser.add_argument("--starts", type=int, nargs="+")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--all", action="store_true", help="print per-start JSON Lines")
    args = parser.parse_args()
    allowed = assignment_study.FIRST if args.variables else FIRST
    starts = args.starts or allowed
    if (len(starts) != len(set(starts))
            or not (set(starts) <= set(allowed)
                    or args.variables and starts == [assignment_study.PRACTICE])):
        parser.error("unassigned or repeated block")
    for start in starts:
        plan,data = block(args.folder,start,args.variables,models=args.models,binary=args.binary,jobs=args.jobs)
        for seed,values in data.items():
            row = compile_one(plan,seed,values)
            print(json.dumps(row,allow_nan=False) if args.all else f"verified spelling {seed}",flush=True)


if __name__ == "__main__":
    main()
