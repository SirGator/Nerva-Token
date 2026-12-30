"""How do item hits distribute within previously complete groups and minimal contrasts?"""
from argparse import ArgumentParser
import json
from pathlib import Path

from recovery.confirmation import PLAN, SEEDS, TARGETS
from recovery.intervals import estimate
from recovery.patterns import components, matched_groups, pattern_changes, responses
from recovery.records import read, series
from recovery_compile import FIRST

STAGES = ("AB", "otherMode", "AA", "outside", "flipR", "flipF", "refresh",
          "refreshBlock", "AB-A", "continueA", "delayed", "AB-early-unseen")


def per_start(row):
    ca = series(row["A"], "A/test")[PLAN.epochs]
    original = responses(row["A"])
    for stage in STAGES:
        current = series(row[stage], "A/test")[PLAN.epochs]
        raw = responses(row[stage])
        for task in ca:
            result = dict(stage=stage, task=task, **matched_groups(ca[task], current[task]))
            result["components"] = components(original[task], raw[task])
            if task in ("new-rule","rule"):
                result["contrasts"] = pattern_changes(ca[task], current[task])
            yield result


def records(folder, starts=FIRST):
    for start in starts:
        plan, rows = read([folder / f"study-{start}.json.gz"])
        if plan != PLAN or tuple(rows) != tuple(range(start, start+3)):
            raise ValueError("unexpected block")
        for seed, row in rows.items():
            for record in per_start(row):
                yield dict(seed=seed, **record)


def assignment_records(folder, starts):
    from recovery_assignment_compile import joined
    for seed, row in joined(folder, raw=folder, starts=starts).items():
        for stage, tasks in row["patterns"].items():
            for task, details in tasks.items():
                yield dict(seed=seed, stage=stage, task=task, **details)


def describe(data):
    """Keep distinct denominators for previously complete groups, items and switches."""
    counts = ("n", "complete", "items", "low", "high")
    causes = ("before", "retained", "wrong_digit", "stop_only", "early_point", "other_first",
              "wrong_both", "first_before", "first_retained")
    rates = ("exact_rate", "first_given_full", "first_given_first", "stop_loss")
    result = dict(
        totals={k:sum(r[k] for r in data.values()) for k in counts},
        distribution=[sum(h) for h in zip(*(r["distribution"] for r in data.values()), strict=True)],
        groups=estimate({s:r["rate"] for s,r in data.items()}),
        within_groups=estimate({s:r["item_rate"] for s,r in data.items()}),
        causes={k:sum(r["components"][k] for r in data.values()) for k in causes},
        **{k:estimate({s:r["components"][k] for s,r in data.items()}) for k in rates})
    labels = data[min(data)].get("contrasts", {}).keys()
    if any(r.get("contrasts", {}).keys() != labels for r in data.values()):
        raise ValueError("unmatched counterfactuals")
    for label in labels:
        pairs = {s:r["contrasts"][label] for s,r in data.items()}
        result[label] = dict(retention=estimate({s:p["rate"] for s,p in pairs.items()}),
                             **{k:sum(p[k] for p in pairs.values())
                                for k in ("before","retained","lost","gained","missed","total")})
    return result


def report(observations, seeds, stages):
    data = {}
    for row in observations:
        key = row["stage"], row["task"], row["seed"]
        if key in data:
            raise ValueError("duplicate pattern")
        data[key] = row
    if set(data) != {(a,k,s) for a in stages for k in TARGETS for s in seeds}:
        raise ValueError("unmatched patterns")
    for a in stages:
        scores = {k:{s:data[a,k,s] for s in seeds} for k in TARGETS}
        for k,r in scores.items():
            yield dict(stage=a, task=k, **describe(r))
        # With the same risk sets, D1 for the first digit minus D1 for exact answers
        # is the excess rate of stop-only losses in R relative to F.
        contrast = {}
        for k in ("exact_rate", "first_given_full", "stop_loss", "first_given_first"):
            paired = {}
            for s in seeds:
                r,f = (scores[t][s]["components"][k] for t in ("rule", "fact"))
                paired[s] = r-f if None not in (r,f) else None
            contrast[k] = estimate(paired)
        yield dict(stage=a, task="rule-minus-fact", **contrast)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--starts", type=int, nargs="+")
    parser.add_argument("--variables", action="store_true")
    parser.add_argument("--report", action="store_true", help="full-cohort descriptive intervals")
    args = parser.parse_args()
    if args.variables:
        from recovery.assignment_study import FIRST as blocks, SEEDS as seeds
        stages = ("AB", "AB16", "refresh", "refreshBlock", "AB-early-unseen")
        load = assignment_records
    else:
        blocks, seeds, stages, load = FIRST, SEEDS, STAGES, records
    starts = args.starts or blocks
    if (len(set(starts)) != len(starts) or not set(starts) <= set(blocks)
            or args.report and set(starts) != set(blocks)):
        parser.error("check requested blocks, report requires the complete sample")
    stream = load(args.folder, starts)
    for record in report(stream, seeds, stages) if args.report else stream:
        print(json.dumps(record, allow_nan=False))


if __name__ == "__main__":
    main()
