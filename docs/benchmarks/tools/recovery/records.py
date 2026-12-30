"""Verify branch identities and decode aligned per-case records from a compact archive."""
from dataclasses import asdict
from itertools import product

import dialog_roles
from .experiment import VERSION, check_dose, endpoints
from .history import SHORT, SHORT_UPDATES, Plan, arms, audit, grid, sequence
from .schedule import BATCH, INDIRECT, settings
from .score import answers, fields, paired, panel, split_panel
from .tasks import WORLDS, World


def check_stage(r, plan, w, name, test, deep):
    arm = arms(plan)[name]
    n = plan.epochs
    count = plan.b_passes if arm.b else plan.passes
    updates = count * (256 if plan.style in INDIRECT else 192)
    if arm.lesson.removeprefix("early-") in SHORT:
        updates = SHORT_UPDATES
    if (r["version"] != VERSION or r["name"] != name or r["plan_spec"] != asdict(plan)
            or r["world"] != asdict(w) or r["arm"] != asdict(arm)
            or r["settings"] != settings(w.seed, n)
            or len(r["exports"]) != n + 1 or r["final"] != r["exports"][-1]
            or set(r["snapshots"]) != {f"epoch-{i:06}.nvs" for i in range(n + 1)}
            or int(r["curve"][-1]["targets"]) != 2 * BATCH * updates
            or int(r["curve"][-1]["update"]) != updates):
        raise ValueError(f"mismatched schedule for {w} {name}")
    if deep:
        rows = sequence(w, plan, arm)
        check_dose(r, rows)
        if r["exposure"] != audit(w, rows):
            raise ValueError("unexpected A exposures")
    schedule = endpoints(plan, arm)
    required = {d + "/valid": epochs for d, epochs in schedule.items()}
    if test:
        required.update({d + "/test": [0, n] for d in schedule})
    if set(r["observations"]) != set(required):
        raise ValueError("missing observation panel")
    for key, epochs in required.items():
        d, split = key.split("/")
        for i, v in zip(epochs, r["observations"][key], strict=True):
            if (v["epoch"] != i or v["sha256"] != r["exports"][i]
                    or v["engine_sha256"] != r["engine"]
                    or v["options"] != ["raw", "--response-wait", "2"]):
                raise ValueError("unmatched checkpoint")
            answers(v, panel(w, d, split))


def read(paths, *, deep=False, partial=False, seeds=None):
    """Merge disjoint blocks of seeds or stages. Never average duplicate trials."""
    table, plans, engines, tests, initial, seen = {}, set(), set(), set(), {}, {}
    for path in paths:
        data = dialog_roles.read(path)
        plan = Plan(**data["plan"])
        plans.add(plan)
        tests.add(data["test"])
        if (data["version"] != VERSION or not data["runs"] or not data["arms"]
                or len(set(data["arms"])) != len(data["arms"])):
            raise ValueError("unknown or empty archive")
        keys = product(data["seeds"], WORLDS)
        for (seed, m), run in zip(keys, data["runs"], strict=True):
            if seeds is not None and seed not in seeds:
                continue
            w = plan.world(seed, m)
            if set(run) != set(data["arms"]):
                raise ValueError("missing branch")
            for name, r in run.items():
                pair = table.setdefault(seed, {}).setdefault(name, {})
                if m in pair:
                    raise ValueError("duplicate branch")
                check_stage(r, plan, w, name, data["test"], deep)
                engines.add(r["engine"])
                if r["arm"]["parent"] is None:
                    if initial.setdefault(seed, r["exports"][0]) != r["exports"][0]:
                        raise ValueError("initial graph mismatch")
                for key, observations in r["observations"].items():
                    for v in observations:
                        # Identical exports, even across worlds, must answer identically.
                        k = v["sha256"], v["questions"]
                        if seen.setdefault(k, v["outputs"]) != v["outputs"]:
                            raise ValueError("non-repeatable responses")
                pair[m] = r
    if not table or (seeds is not None and set(seeds) != set(table)):
        raise ValueError("missing seed")
    if len(plans) != 1 or len(tests) != 1 or len(engines) != 1:
        raise ValueError("incompatible experiments")
    plan = plans.pop()
    required = set(next(iter(table.values())))
    for seed, row in table.items():
        if set(row) != required:
            raise ValueError("unbalanced branches")
        for name, pair in row.items():
            parent = arms(plan)[name].parent
            if parent and (not partial or parent in row):
                for m, r in pair.items():
                    source = row[parent][m]
                    if (source["final"] != r["exports"][0]
                            or source["snapshots"][f"epoch-{plan.epochs:06}.nvs"] != r["source"]):
                        raise ValueError("wrong starting checkpoint")
    return plan, table


def series(pair, key):
    d, split = key.split("/")
    obs = {m: {v["epoch"]: v for v in r["observations"][key]} for m, r in pair.items()}
    if set(obs["12"]) != set(obs["21"]):
        raise ValueError("unmatched time points")
    return {i: paired({m: split_panel(World(**pair[m]["world"]), d, split, obs[m][i])
                       for m in WORLDS}) for i in obs["12"]}


def expand(r, *, experiment, revision, world_type=World):
    """Lossless long table, including world labels, question strings and both output fields."""
    w = world_type(**r["world"])
    n = r["plan_spec"]["epochs"]
    for key, values in r["observations"].items():
        domain, split = key.split("/")
        cases = panel(w, domain, split)
        known = len(w.pairs(domain, split)) * 24
        for obs in values:
            epoch = obs["epoch"]
            update = grid(r["arm"]["lesson"], int(r["curve"][-1]["update"]), n)[epoch]
            phase = ("initial" if not update else
                     next(t["phase"] for t in r["curve"] if int(t["update"])>=update))
            for j, (q, output) in enumerate(zip(cases, answers(obs, cases), strict=True)):
                data = split if j < known else "novel-" + split
                group = [w.seed, domain, data, q.kind, q.left, q.right]
                yield dict(experiment=experiment, revision=revision, seed=w.seed, world=w.mapping,
                           arm=r["name"], phase=r["arm"]["lesson"], learning_phase=phase,
                           epoch=epoch, update=update,
                           examples=update * BATCH, targets=2 * update * BATCH, checkpoint=obs["sha256"],
                           split=data, domain=domain, intervention="native", dose=0, kind=q.kind,
                           group=group, id=group + [q.index, w.mapping], prompt=q.prompt, target=q.answer,
                           raw=output, **fields(output, q.answer))
