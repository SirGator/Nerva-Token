"""Paired dose, projection and final transfer measurements. One independent unit per seed."""
from dataclasses import asdict
from statistics import mean

from .assessment import both_scores
from .contrasts import final_names
from .doses import CONTACTS, DRAWS, GATE, PULSES, UNITS, compare_units, interventions
from .metrics import area, grouped, transitions
from .score import Scores, answers, paired, panel, questions
from .tasks import WORLDS, World

DOSES = {"edges":CONTACTS, "pulse":PULSES, "bias-up":GATE, "bias-down":GATE,
         "targeted":UNITS, "matched":UNITS}
REPEATED = ("edges","pulse","matched")


def int_keys(d):
    return {int(i):x for i,x in d.items()}


def control_check(rec):
    cal = rec["calibration"]
    props = int_keys(cal["info"])
    actual = sorted(props, key=lambda i:(-props[i]["rank_value"],i))[:4]
    seed = rec["world"]["seed"]
    if (actual != cal["top"] or len(props)!=32
            or cal["matched"] != [compare_units(props,actual,seed,d) for d in DRAWS]):
        raise ValueError("unexpected cell controls")
    g = {k:int_keys(v) for k,v in rec["graph_a"].items() if k!="gate"}
    masks = list(interventions(g,cal,seed))
    for stage in rec["results"].values():
        rows = stage["observations"]
        if stage["release"]["outputs"] != rows[0]["outputs"]:
            raise ValueError("irreversible probe")
        for spec,r in zip(masks,rows,strict=True):
            if (spec != (r["kind"],r["draw"],r["dose"],r["opts"])
                    or r["sha256"] != rows[0]["sha256"]
                    or (r["dose"]==0 and rows[0]["outputs"]!=r["outputs"])):
                raise ValueError("mismatched perturbation")


def curve(steps,ys):
    if all(y is None for y in ys):
        return dict(values=ys,auc=None,below=None)
    if any(y is None for y in ys) or ys[0]!=1:
        raise ValueError("unmatched risk set")
    points = list(zip(steps,ys,strict=True))
    return dict(values=ys, auc=area(points),
                below=next((x for x,y in points if y<0.8),None))


def dose_curves(pair):
    for rec in pair.values():
        control_check(rec)
    for stage in ("A","AB"):
        results={}
        arms={m:rec["results"][stage]["observations"] for m,rec in pair.items()}
        for i,r in enumerate(arms["12"]):
            current=both_scores(pair,{m:arms[m][i] for m in WORLDS})
            if i==0:
                baseline=current
                continue
            if r["dose"]==0:
                continue
            for key,score in current.items():
                for unit in ("items","groups"):
                    before=getattr(baseline[key],unit)
                    after=getattr(score,unit)
                    t=transitions(before,after)
                    results[unit,key,r["kind"],r["draw"],r["dose"]]=t
        for key in baseline:
            for unit in ("items","groups"):
                old=getattr(baseline[key],unit)
                n=sum(old.values())
                for kind,x in DOSES.items():
                    trials=DRAWS if kind in REPEATED else (0,)
                    counts=[[results[unit,key,kind,i,strength] for i in trials] for strength in x[1:]]
                    ys=([1.]+[mean(t.retention for t in values) for values in counts]
                        if n else [None]*len(x))
                    yield dict(source=stage,kind=kind,task=key,unit=unit,initial=n,total=len(old),
                               doses=list(x),**curve(x,ys),
                               transitions=[[asdict(t) for t in values] for values in counts])


def digit_scores(pair,method,j=0):
    """External probes decide only the first digit. They cannot emit the closing point."""
    items={}
    for m in WORLDS:
        rec=pair[m]
        world=World(**rec["world"])
        split=rec["split"]
        cases=panel(world,"A",split)
        n=24*len(world.pairs("A",split))
        predicted=rec["predictions"][method][j]
        source=method.split("-")[-1]
        if (rec["observations"][source]["evaluation"]["questions"]!=questions(cases)
                or not set(predicted)<=set("12")):
            raise ValueError("unmatched probe response")
        for i,(q,y) in enumerate(zip(cases,predicted,strict=True)):
            key=("new-" if i>=n else "")+q.kind
            items.setdefault(key,{})[m,q.left,q.right,q.index]=y==q.answer[0]
    return {k:Scores(v,grouped(((i,i[1:3],y) for i,y in v.items()),16)) for k,v in items.items()}


def signals(pair):
    for method,columns in pair["12"]["predictions"].items():
        predictions=[digit_scores(pair,method,i) for i in range(len(columns))]
        source=method.split("-")[-1]
        for task,score in predictions[0].items():
            flags=[]
            for m,rec in pair.items():
                obs=rec["observations"][source]["evaluation"]
                world=World(**rec["world"])
                split=rec["split"]
                cases=panel(world,"A",split)
                n=24*len(world.pairs("A",split))
                raw=answers(obs,cases)
                for i,(q,y) in enumerate(zip(cases,raw,strict=True)):
                    if ("new-" if i>=n else "")+q.kind!=task:
                        continue
                    flags.append((y==q.answer,y[0]==q.answer[0],
                                  obs["correct_digit_preference"][i]==q.answer[0],
                                  obs["margin"][i],obs["stop_margin"][i]))
            a,b,c,h,z=zip(*flags)
            yield dict(method=method,task=task,n=len(flags),native=sum(a),first=sum(b),binary=sum(c),
                       margin=mean(h),stop_margin=mean(z),probe=sum(score.items.values()),
                       groups=sum(score.groups.values()),total_groups=len(score.groups),
                       random=mean(sum(s[task].items.values()) for s in predictions[1:]))


def margins(pair,stage="A"):
    out={"fact":{},"rule":{}}
    for m,rec in pair.items():
        w=World(**rec["world"])
        cases=w.panel("A",rec["split"])
        observation=rec["observations"][stage]["evaluation"]
        for j,q in enumerate(cases):
            if q.kind in out:
                out[q.kind][m,q.left,q.right,q.index]=observation["margin"][j]
    return out


def final_scores(pair,stage):
    rows={}
    for m,rec in pair.items():
        obs=rec["observations"][stage]
        cases=final_names(World(**rec["world"]),obs["domain"],rec["split"])
        rows[m]=[("new-",cases,answers(obs,cases))]
    return paired(rows)
