"""Descriptive decomposition of the shared-target interventions, always paired by start."""
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import mean

from recovery.paired_cells import CONFIRM, KINDS, SOURCES, STAGES
from recovery.tasks import WORLDS
from recovery_cells_check import MEASURES, PRIMARY_TASKS, compile_blocks, contrast, report
from recovery_compile import FIRST
from recovery_results import paired


def properties(source, c):
    weights = c["weights"]
    w = weights["common-"+source]
    first = c["activity"]["A"][source]
    last = c["activity"]["AB"][source]
    result = dict(common=w["n"], inner=weights["core-"+source]["n"],
                  outputs=weights["out-"+source]["n"],
                  remaining=weights["all-"+source]["n"] - w["n"],
                  magnitude_a=w["a"], magnitude_ab=w["ab"], absolute_change=w["change"])
    for task in PRIMARY_TASKS:
        result[task+"_a"] = first[task]
        result[task+"_ab"] = last[task]
        result[task+"_change"] = last[task] - first[task]
    if result["remaining"] < 0 or result["inner"] + result["outputs"] != w["n"]:
        raise ValueError("unmatched scope counts")
    return result


def anatomy(rows):
    by_key = {}
    per_world = []
    for s, row in rows.items():
        currents = {}
        for m in WORLDS:
            c = row["cells"][m]
            left, right = c["sources"]["r"], c["sources"]["f"]
            records = {k:properties(k, c) for k in SOURCES}
            if (left["sign"] != right["sign"] or c["ids"]["r"] == c["ids"]["f"]
                    or any(records["r"][p] != records["f"][p] for p in ("common","inner","outputs"))):
                raise ValueError("unmatched source pair")
            per_world.append(dict(seed=s, world=m, ids=c["ids"], sign=left["sign"], **records))
            for metric in records["r"]:
                for k, x in records.items():
                    currents.setdefault((k, metric), []).append(x[metric])
                currents.setdefault(("r_minus_f", metric), []).append(
                    records["r"][metric] - records["f"][metric])
        for key, values in currents.items():
            by_key.setdefault(key, {})[s] = mean(values)
    summaries = {k:{} for k in (*SOURCES, "r_minus_f")}
    for (role, metric), sample in by_key.items():
        summaries[role][metric] = paired(sample, float)
    same_pair = sum(r["cells"]["12"]["ids"] == r["cells"]["21"]["ids"] for r in rows.values())
    return dict(pairs=per_world, estimates=summaries, same_pair=same_pair,
                inhibitory=sum(x["sign"] < 0 for x in per_world),
                empty=sum(x["r"]["common"] == 0 for x in per_world))


def responses(rows, stage, label, task):
    sample = {s:r["stages"][stage][label][task] for s, r in rows.items()}
    y = {measure:paired(sample, lambda r:r[measure]) for measure in MEASURES}
    for unit in ("items", "groups"):
        y[unit+"_changes"] = {
            k:sum(r["transitions"][unit][k] for r in sample.values())
            for k in ("before", "after", "lost", "gained", "retained", "missed", "total")
        }
    y["wrong_stop_only"] = paired(sample, lambda r:r["first"]-r["exact"])
    return y


def comparison(rows, stage, task):
    """Same orientation as the two registered directions. Nonadditivity is descriptive."""
    out = {}
    for domain in KINDS:
        for measure in MEASURES:
            if stage == "A" and task in PRIMARY_TASKS and domain == "common" and measure == "exact":
                continue
            out[domain+"/"+measure] = paired(
                rows, lambda r:contrast(r["stages"][stage], domain, task, measure))
    out["common_minus_core_and_out"] = paired(rows, lambda r:
        contrast(r["stages"][stage], "common", task)
        - contrast(r["stages"][stage], "core", task)
        - contrast(r["stages"][stage], "out", task))
    out["exact_minus_first"] = paired(rows, lambda r:
        contrast(r["stages"][stage], "common", task)
        - contrast(r["stages"][stage], "common", task, "first"))
    out["both_minus_single_losses"] = paired(rows, lambda r:
        r["stages"][stage]["common-r"][task]["exact"]
        + r["stages"][stage]["common-f"][task]["exact"]
        - r["stages"][stage]["common-both"][task]["exact"]
        - r["stages"][stage]["native"][task]["exact"])
    return out


def describe(rows):
    main = report(rows)
    data = {}
    for stage in STAGES:
        for task in ("fact", "rule", "new-rule", "B-fact", "B-rule", "B-new-rule"):
            data[stage+"/"+task] = dict(
                arms={k:responses(rows, stage, k, task) for k in rows[CONFIRM[0]]["stages"][stage]},
                contrasts=comparison(rows, stage, task))
    return dict(report=main, anatomy=anatomy(rows), outcomes=data,
                costs=dict(cpu=sum(r["cpu"] for r in rows.values()),
                           calls=sum(r["calls"] for r in rows.values()),
                           peak=max(r["peak"] for r in rows.values())))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    all_rows = compile_blocks(args.folder, FIRST)
    result = describe({s:all_rows[s] for s in CONFIRM})
    if args.figure:
        from recovery_cell_figure import render
        render(result, args.figure)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
