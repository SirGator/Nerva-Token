"""Audit variable programs with the same dose and checkpoint checks as the original grammar."""
from dataclasses import asdict
from itertools import product

import dialog_roles
from .experiment import VERSION
from .history import arms
from .records import check_stage
from .score import paired, split_panel
from .tasks import WORLDS
from .variables import Program


def read_block(path, plan, seeds, names, *, test, deep=False, parents=None):
    data = dialog_roles.read(path)
    if (data["version"] != VERSION or data["plan"] != asdict(plan)
            or data["test"] is not test or tuple(data["arms"]) != tuple(names)
            or tuple(data["seeds"]) != tuple(seeds) or not seeds or not names
            or len(set(names)) != len(names) or len(set(seeds)) != len(seeds)):
        raise ValueError("unmatched variable program block")
    table, initial, seen = {}, {}, {}
    engines = set()
    tree = arms(plan)
    for (seed, m), run in zip(product(seeds, WORLDS), data["runs"], strict=True):
        w = plan.world(seed, m)
        if tuple(run) != tuple(names):
            raise ValueError("unexpected variable branches")
        for key, record in run.items():
            check_stage(record, plan, w, key, test, deep)
            engines.add(record["engine"])
            parent = tree[key].parent
            source = record["exports"][0]
            if parent:
                if parent in run:
                    previous = run[parent]
                elif parents and seed in parents and parent in parents[seed]:
                    previous = parents[seed][parent][m]
                else:
                    raise ValueError("unverified parent")
                if (previous["final"] != source or record["engine"] != previous["engine"]
                        or record["world"] != previous["world"]
                        or previous["snapshots"][f"epoch-{plan.epochs:06}.nvs"] != record["source"]):
                    raise ValueError("inconsistent branch input")
            elif record["source"] is not None or initial.setdefault(seed, source) != source:
                raise ValueError("unmatched initialization")
            for panel in record["observations"].values():
                for obs in panel:
                    label = (obs["sha256"], obs["questions"])
                    if seen.setdefault(label, obs["outputs"]) != obs["outputs"]:
                        raise ValueError("inconsistent repeated output")
            table.setdefault(seed, {}).setdefault(key, {})[m] = record
    if len(engines) != 1:
        raise ValueError("mixed training binaries")
    return table


def series(pair, key):
    domain, split = key.split("/")
    worlds = {m:Program(**pair[m]["world"]) for m in WORLDS}
    rows = {}
    for first, second in zip(*(pair[m]["observations"][key] for m in WORLDS), strict=True):
        epoch = first["epoch"]
        if epoch != second["epoch"] or epoch in rows:
            raise ValueError("unaligned checkpoints")
        rows[epoch] = paired({m:split_panel(worlds[m], domain, split, obs)
                              for m, obs in zip(WORLDS, (first,second), strict=True)})
    return rows
