"""Audit old rule influence on native output values without fitting a new decoder."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
from pathlib import Path

from assistant_run import digest
import dialog_roles
from dialog_word_steps import sha
from recovery import assignment_study
from recovery.confirmation import SEEDS
from recovery.frozen import Request, run
from recovery.output import (METRICS, PANELS, PROTOCOL, STRATA, aligned, include,
                             prompts, stages, summarize)
from recovery.score import answers
from recovery.spelling import questions
from recovery.tasks import ALPHABET, WORLDS
from recovery_compile import FIRST
from recovery_results import paired
from recovery_spelling import block as spelling, cases as spelling_cases, origin
from recovery_transfer import store


def measure(models, binary, world, data, variables):
    graph = f"{world.seed}-{world.mapping}"
    cases = prompts(world)
    output = {}
    for name in stages(variables):
        branch,_ = origin(name)
        ref = data[name][world.mapping][0]
        folder = models/"dose-16"/graph/"AB" if name == "AB16" else models/graph/branch
        model = folder/(str(ref["epoch"])+".nvt")
        if digest(model) != ref["sha256"]:
            raise ValueError("unmatched native snapshot")
        observation,(first,_,_) = run(binary,model,cases,states=True)
        digits = first[:, [ALPHABET.index("1"),ALPHABET.index("2")]]
        output[name] = dict(**observation,digit_logits=digits.tolist())
    return dict(seed=world.seed,world=world.mapping,observations=output)


def validate(saved, plan, data, variables, sources, engine):
    if (saved["protocol"] != PROTOCOL or saved["variables"] != variables
            or saved["parents"] != sources):
        raise ValueError("unmatched output archives")
    outputs, effects = {}, {}
    for s,record in zip(data,saved["runs"],strict=True):
        if (len(record)!=2 or any((r["seed"],r["world"])!=(s,m)
                or tuple(r["observations"])!=stages(variables)
                for r,m in zip(record,WORLDS,strict=True))):
            raise ValueError("unmatched world")
        worlds = {m:plan.world(s,m) for m in WORLDS}
        raw = {m:r["observations"] for m,r in zip(WORLDS,record,strict=True)}
        for name in stages(variables):
            observations = {m:raw[m][name] for m in WORLDS}
            original = {}
            for m,obs in observations.items():
                ref,previous = data[s][name][m]
                w = worlds[m]
                entries = prompts(w)
                fingerprint = sha("".join(Request(q.prompt).wire() for q in entries))
                baseline = [y for ds in PANELS for q,y in zip(questions(w,ds),previous[ds],strict=True)
                            if include(q)]
                original[m] = answers(obs,entries)
                if (obs["sha256"] != ref["sha256"] or obs["opts"] or "donor" in obs or "groups" in obs
                        or obs["requests"] != fingerprint or obs["engine"] != engine
                        or baseline != original[m]):
                    raise ValueError("different request, intervention or output")
            effects.setdefault(s,{})[name] = aligned(worlds,observations,original)
            if name in ("C0","onlyB") and any(observations["12"][k] != observations["21"][k]
                    for k in ("sha256","outputs","digit_logits","questions")):
                raise ValueError("different world control")
        outputs[s] = raw
    return effects,outputs


def block(folder, start, variables, *, models=None, binary=None, jobs=2):
    if (models is None) != (binary is None) or jobs<1:
        raise ValueError("provide both the model root and the diagnostic program")
    plan,data = spelling(folder,start,variables)
    reference = folder/f"{'frozen' if variables else 'probes'}-{start}.json.gz"
    probes = dialog_roles.read(reference)
    engine = probes["engine"] if variables else probes["records"][0]["engine"]
    paths = (folder/f"spelling-{start}.json.gz",reference)
    sources = {p.name:digest(p) for p in paths}
    path = folder/f"output-{start}.json.gz"
    if binary and not path.exists():
        if digest(binary) != engine:
            raise ValueError("use the same instrument for all frozen measurements")
        with ThreadPoolExecutor(jobs) as pool:
            jobs_by_start = [[pool.submit(measure,models,binary,plan.world(s,m),values,variables)
                              for m in WORLDS] for s,values in data.items()]
            runs = [[f.result() for f in pair] for pair in jobs_by_start]
        raw = dict(protocol=PROTOCOL,parents=sources,variables=variables,runs=runs)
        validate(raw,plan,data,variables,sources,engine)
        store(path,raw)
    effects,outputs = validate(dialog_roles.read(path),plan,data,variables,sources,engine)
    return plan,data,effects,outputs


def cases(plan, seed, m, arm, datum, observation, effects):
    rows = (case for dataset in PANELS for case in spelling_cases(plan,seed,m,arm,datum,dataset)
            if case["kind"]=="rule" and case["id"][-2] in (2,3,4,5))
    for row,(one,two) in zip(rows,observation["digit_logits"],strict=True):
        part = row["split"]
        q = row["id"]
        key = part,q[4],q[5]
        lost = effects["A"][key]["complete"] and not effects["AB"][key]["complete"]
        yield dict(row,experiment="output-"+row["experiment"], logit_1=one, logit_2=two,
                   instrument=observation["engine"], lost=lost, display=effects[arm][key])

def report(rows, variables):
    if set(rows) != set(assignment_study.SEEDS if variables else SEEDS):
        raise ValueError("the descriptive estimates need all starts")
    for part in STRATA:
        for unit in ("all","lost"):
            subset = {s:r[part][unit] for s,r in rows.items()}
            for name in (*stages(variables),"AB-minus-A","AB-minus-priorB"):
                def value(row,k):
                    if not row["n"]:
                        return None
                    x = row["stages"]
                    if "-minus-" in name:
                        return x["AB"][k]-x[name.split("-minus-")[1]][k]
                    return x[name][k]
                yield dict(part=part,unit=unit,branch=name,n=sum(r["n"] for r in subset.values()),
                           **{k:paired(subset,lambda r:value(r,k)) for k in METRICS})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--variables",action="store_true")
    parser.add_argument("--starts",type=int,nargs="+")
    parser.add_argument("--jobs",type=int,default=2)
    parser.add_argument("--models",type=Path)
    parser.add_argument("--binary",type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--all",action="store_true")
    group.add_argument("--report",action="store_true")
    group.add_argument("--cases",type=int)
    parser.add_argument("--world",choices=WORLDS)
    parser.add_argument("--arm")
    args = parser.parse_args()
    allowed = assignment_study.FIRST if args.variables else FIRST
    starts = args.starts or allowed
    if args.cases is not None:
        seed, m, arm = args.cases, args.world or "12", args.arm or "AB"
        first = next((s for s in allowed if s<=seed<s+3),None)
        if args.variables and seed == assignment_study.PRACTICE:
            first = seed
        if first is None or arm not in stages(args.variables) or args.starts or args.models or args.binary:
            parser.error("unassigned case or arm, or incompatible options")
        plan,data,effects,outputs = block(args.folder,first,args.variables)
        for row in cases(plan,seed,m,arm,data[seed][arm][m],outputs[seed][m][arm],effects[seed]):
            print(json.dumps(row,allow_nan=False))
        return
    if (args.world or args.arm or len(starts)!=len(set(starts)) or (args.report and set(starts)!=set(allowed))
            or not (set(starts)<=set(allowed) or args.variables and starts==[assignment_study.PRACTICE])):
        parser.error("check requested blocks, grammar and individual selections")
    summaries = {}
    for start in starts:
        _,_,effects,_ = block(args.folder,start,args.variables,models=args.models,binary=args.binary,
                              jobs=args.jobs)
        for s,arms in effects.items():
            summaries[s] = summarize(arms)
            if args.all:
                print(json.dumps(dict(seed=s,parts=summaries[s]),allow_nan=False))
            elif not args.report:
                print(f"verified output {s}",flush=True)
    if args.report:
        for row in report(summaries,args.variables):
            print(json.dumps(row,allow_nan=False))


if __name__ == "__main__":
    main()
