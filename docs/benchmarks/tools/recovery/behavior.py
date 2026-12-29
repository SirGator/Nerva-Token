"""Paired retrieval, dose-zero controls, and retrospective technical restorations."""
from itertools import chain

from assistant_run import digest
import dialog_roles
from .contrasts import final_names, retrieval, variants
from .frozen import drive, run
from .history import Plan, arms, sequence
from .score import panel, questions
from .tasks import World

TIMING = ("intact", "cells", "traces", "empty", "pause1", "pause4", "pause16",
          "wait0", "wait1", "wait3", "wait4", "wait8", "separator",
          "matching", "foreign", "filler", "other-question")
SHARED = ("matching", "foreign", "filler", "wait1", "wait3")
GROUPS = ("weights", "memory", "biases", "gate", "memory,biases,gate", "weights,memory,biases,gate")
COMPLETE = GROUPS[-1]
OPTIONS = {"no-read": ("--no-read",), "no-write": ("--write-scale", "0")}


def state(folder, name, epoch=None):
    stage = dialog_roles.read(folder / name / "stage.json.gz")
    n = stage["plan_spec"]["epochs"]
    i = epoch if epoch is not None else n
    model = folder / name / f"{i}.nvt"
    if digest(model) != stage["exports"][i]:
        raise ValueError(f"mismatched export {model}")
    return model, stage


def both(w, split):
    return panel(w, "A", split) + panel(w, "B", split)


def certify(folder, name, model, obs, w, split, epoch, domain):
    matching = list((folder / name).glob(f"{domain}-{split}-*.json.gz"))
    if len(matching) != 1:
        raise ValueError(f"missing native reference: {name} {domain} {split}")
    ref = next(x for x in dialog_roles.read(matching[0]) if x["epoch"] == epoch)
    cases = panel(w, domain, split)
    width = 2 * len(cases)
    j = 0 if domain == "A" else width
    if (ref["sha256"] != digest(model) or ref["questions"] != questions(cases)
            or ref["outputs"] != obs["outputs"][j:j+width]):
        raise ValueError("instrumentation differs from native answer")


def behavior(folder, binary, split):
    ca, origin = state(folder, "A")
    plan = Plan(**origin["plan_spec"])
    w = World(**origin["world"])
    cab, later = state(folder, "AB")
    c0, _ = state(folder, "A", 0)
    prior, _ = state(folder, "priorB")
    only, _ = state(folder, "onlyB")
    if later["exports"][0] != origin["final"] or later["source"] != origin["snapshots"][f"epoch-{plan.epochs:06}.nvs"]:
        raise ValueError("not a direct continuation")
    cases = both(w, split)
    controls = {"A": ca, "AB": cab, "initial": c0, "priorB": prior, "onlyB": only}
    data = {}
    for key, model in controls.items():
        obs = {"native": run(binary, model, cases)}
        if key in ("A", "AB"):
            certify(folder, key, model, obs["native"], w, split, plan.epochs, "A")
            if key == "AB":
                certify(folder, key, model, obs["native"], w, split, plan.epochs, "B")
        for label in TIMING if key in ("AB", "A") else SHARED:
            obs[label] = run(binary, model, cases, requests=retrieval(w, cases, label))
        if key in ("A", "AB"):
            if key == "A":
                teaching = sequence(w, plan, arms(plan)["AB"])
                # Teacher-forced B through the first generated token, including both wait ticks.
                # This matches all pre-decision inputs consumed by the two-target loss.
                seq = list(chain.from_iterable(teaching))
                prelude = "".join(drive(q.prompt, 2, q.answer[0]) for q in seq)
                if sum(len(q.prompt) + 3 for q in seq) != later["exposure"]["ticks"]:
                    raise ValueError("unmatched drive-only control")
                obs["no-learning"] = run(binary, model, cases, prelude=prelude)
            for label, opts in OPTIONS.items():
                obs[label] = run(binary, model, cases, opts=opts)
            obs["sham"] = run(binary, model, cases, donor=model, groups=COMPLETE)
            for parts in GROUPS:
                obs[parts] = run(binary, model, cases, donor=cab if key == "A" else ca, groups=parts)
            obs["released"] = run(binary, model, cases)
            for label in ("intact", "sham", "released", "no-learning"):
                if label in obs and obs[label]["outputs"] != obs["native"]["outputs"]:
                    raise ValueError(f"unexpected effect of control {label}")
        data[key] = obs
        print("retrieval",w.seed,w.mapping,key,flush=True)
    for key, other in [("A", "AB"), ("AB", "A")]:
        if data[key][COMPLETE]["outputs"] != data[other]["native"]["outputs"]:
            raise ValueError("incomplete restoration")
    return dict(observations=data, world=origin["world"], plan=origin["plan_spec"], split=split)


def reconstruction(folder, binary, split):
    _, origin = state(folder,"A")
    w = World(**origin["world"])
    controls = variants(w, split)
    data = {}
    for key in ("A","AB","AB-A","priorB"):
        model, _ = state(folder,key)
        data[key] = {label:run(binary,model,queries) for label,queries in controls.items()}
    return dict(observations=data, world=origin["world"], plan=origin["plan_spec"], split=split)


def final_check(folder, binary, split, branches):
    _, origin = state(folder,"A")
    w = World(**origin["world"])
    data = {}
    for key in branches:
        model, stage = state(folder,key)
        target = stage["arm"]["lesson"].removeprefix("early-")
        domain = "new" if target in ("new","untrained") else "A"
        data[key] = dict(domain=domain, **run(binary,model,final_names(w,domain,split)))
    return dict(observations=data, world=origin["world"], plan=origin["plan_spec"], split=split)
