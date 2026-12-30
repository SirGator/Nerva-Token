"""Audit the paired cell experiment and estimate both directional contrasts over independent starts."""
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import mean

from recovery.assessment import both_scores, read_diagnostics
from recovery.behavior import both
from recovery.compile import compare
from recovery.intervals import decide, estimate
from recovery.paired_cells import CONFIRM, KINDS, STAGES, activity, audit
from recovery.score import answers, panel
from recovery.tasks import WORLDS, World
from recovery_cells import KIND
from recovery_compile import FIRST

PRIMARY_TASKS = ("fact","new-rule")
MEASURES = ("exact", "first", "stop", "groups")


def anatomy(probe, data):
    info = probe["calibration"]["info"]
    a,b = probe["graph_a"],probe["graph_ab"]
    weights = {}
    for key, ids in data["masks"].items():
        if key in ("native","release"):
            continue
        x,y = ([g["edges"][str(i)][2] for i in ids] for g in (a,b))
        weights[key] = dict(n=len(ids), a=sum(x), ab=sum(y),
                            change=sum(abs(v-u) for u,v in zip(x,y,strict=True)))
    return dict(ids=data["ids"], sources={k:info[str(i)] for k,i in data["ids"].items()},
                weights=weights)


def parts(pair, observations, *, world_type=World):
    """Align digit and stop scores separately while preserving both A and B questions."""
    per_task = {}
    for m in WORLDS:
        world = world_type(**pair[m]["world"])
        cases = both(world,"test")
        n = len(panel(world, "A","test"))
        known = {d:set(world.names(d)) for d in ("A","B")}
        for i,(q,y) in enumerate(zip(cases,answers(observations[m],cases),strict=True)):
            domain = "A" if i<n else "B"
            prefix = "" if domain=="A" else "B-"
            key = prefix + ("" if q.left in known[domain] else "new-") + q.kind
            counts = per_task.setdefault(key,dict(n=0, first=0, stop=0, exact=0))
            counts["n"] += 1
            counts["first"] += int(q.answer[0]==y[0])
            counts["stop"] += int(y[1]==".")
            counts["exact"] += int(q.answer==y)
    return per_task


def stage_outcomes(pair, stage, *, world_type=World):
    results = {}
    before = both_scores(pair,{m:r["observations"][stage]["native"] for m,r in pair.items()},
                         world_type=world_type)
    for label in pair["12"]["masks"]:
        observations = {m:rec["observations"][stage][label] for m,rec in pair.items()}
        after = both_scores(pair,observations,world_type=world_type)
        summary = parts(pair,observations,world_type=world_type)
        changes = compare(before,after)
        results[label] = {}
        for task, counts in summary.items():
            items = changes[task]["items"]
            groups = changes[task]["groups"]
            if counts["n"]!=items["total"] or counts["exact"]!=items["after"]:
                raise ValueError("unmatched response categories")
            results[label][task] = dict(
                exact=counts["exact"]/counts["n"], first=counts["first"]/counts["n"],
                stop=counts["stop"]/counts["n"], groups=groups["after"]/groups["total"],
                transitions=changes[task])
    return results


def contrast(stage, scope, task, measure="exact"):
    """Positive for a stronger rule deficit after r, and a stronger fact deficit after f."""
    x = stage[scope+"-r"][task][measure]
    y = stage[scope+"-f"][task][measure]
    return x-y if task in ("fact","B-fact") else y-x


def compile_one(row):
    probes, data = row["robustness"], row[KIND]
    for m in WORLDS:
        audit(probes[m], data[m])
    checks = [o for d in data.values() for o in d["checks"].values()]
    scores = [o for d in data.values() for stage in d["observations"].values() for o in stage.values()]
    return dict(cells={m:dict(**anatomy(probes[m],data[m]),
                              activity=activity(data[m],row["signals"][m])) for m in WORLDS},
                stages={k:stage_outcomes(data, k) for k in STAGES},
                cpu=sum(o["cpu_s"] for o in checks+scores),
                peak=max(o["peak_rss_kib"] for o in checks+scores), calls=len(checks)+len(scores))


def compile_blocks(folder, starts):
    if not starts or len(set(starts))!=len(starts) or not set(starts)<=set(FIRST):
        raise ValueError("invalid study assignment")
    results = {}
    engines = set()
    for start in starts:
        rows = read_diagnostics([folder/f"{tag}-{start}.json.gz" for tag in ("probes","cells")])
        if tuple(rows)!=tuple(range(start,start+3)):
            raise ValueError("unmatched starts")
        for s,row in rows.items():
            engines.add(row[KIND]["12"]["engine"])
            results[s] = compile_one(row)
    if len(engines)!=1:
        raise ValueError("different instruments")
    return results


def report(rows):
    if set(rows)!=set(CONFIRM):
        raise ValueError("need exactly the sixteen prespecified starts")
    return paired_report(rows)


def paired_report(rows):
    """Same two contrasts in either grammar, after checking the respective cohort."""
    tests = {}
    detail = {}
    for seed, row in rows.items():
        detail[seed] = {k:contrast(row["stages"]["A"],"common",k) for k in PRIMARY_TASKS}
    for task in PRIMARY_TASKS:
        test = estimate({s:x[task] for s,x in detail.items()},coverage=.975)
        tests[task] = dict(**test, **decide(test["interval"],.10))
    extra = {}
    for stage in STAGES:
        for scope in KINDS:
            for task in ("fact","rule","new-rule","B-fact","B-rule","B-new-rule"):
                name = "/".join((stage,scope,task))
                extra[name] = {measure:estimate({s:contrast(r["stages"][stage],scope,task,measure)
                                                for s,r in rows.items()}) for measure in MEASURES
                               if (stage,scope,task,measure) not in
                               [("A","common",t,"exact") for t in PRIMARY_TASKS]}
    anatomy = [c for r in rows.values() for c in r["cells"].values()]
    sizes = {k:[c["weights"][k]["n"] for c in anatomy] for k in anatomy[0]["weights"]}
    return dict(n=len(detail), primary=tests, by_start=detail, secondary=extra,
                positive=all(t["direction"]=="positive" for t in tests.values()),
                relevant=all(t["relevance"]=="positive" for t in tests.values()),
                same_positive=sum(min(v.values())>0 for v in detail.values()),
                same_relevant=sum(min(v.values())>.1+1e-12 for v in detail.values()),
                edges={k:dict(min=min(v),max=max(v),mean=mean(v)) for k,v in sizes.items()})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--starts", type=int, nargs="+", choices=FIRST, default=FIRST)
    parser.add_argument("--all", action="store_true", help="emit full per-start records as JSON Lines")
    args = parser.parse_args()
    rows = compile_blocks(args.folder,args.starts)
    if args.all:
        for seed,row in rows.items():
            print(json.dumps(dict(seed=seed, confirm=seed in CONFIRM, **row), allow_nan=False))
    else:
        selected = {s:r for s,r in rows.items() if s in CONFIRM}
        print(json.dumps(report(selected),indent=2, allow_nan=False))


if __name__=="__main__":
    main()
