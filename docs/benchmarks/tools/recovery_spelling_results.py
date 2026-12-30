"""Report counterfactual use of each spelling position separately within paired starts."""
from argparse import ArgumentParser
import json
from pathlib import Path

from recovery import assignment_study
from recovery.confirmation import SEEDS
from recovery.spelling import EXPECTED
from recovery.tasks import WORLDS
from recovery_compile import FIRST
from recovery_results import paired
from recovery_spelling import arms, block, cases, compile_one


def fractions(c):
    return dict(items=c["items"]/c["total"], groups=c["complete"]/c["groups"],
                switch=c["switch"]/c["pairs"], changed=c["changed"]/c["pairs"],
                both=c["both"]/c["displays"])


def passed(c):
    return 10*c["items"] >= 9*c["total"] and 4*c["complete"] >= c["groups"]


def summary(sample, dataset):
    """For both positions use the same descriptive thresholds, also in the indirect control."""
    keys = ("all", *EXPECTED[dataset])
    if any(set(table) != set(keys) for table in sample.values()):
        raise ValueError("unbalanced name categories")
    unit = {s:{k:fractions(r[k]) for k in keys} for s,r in sample.items()}
    parts = {k:{score:paired(unit,lambda r:r[k][score])
                for score in ("items","groups","switch","changed","both")} for k in keys}
    if dataset != "within":
        parts["pass_first"] = paired(sample,lambda r:passed(r["first"]))
        parts["pass_last"] = paired(sample,lambda r:passed(r["last"]))
        parts["pass_both"] = paired(sample,lambda r:passed(r["first"]) and passed(r["last"]))
        for a,b in (("first","last"),("first","none"),("last","none")):
            parts[a+"_minus_"+b] = paired(unit,lambda r:r[a]["switch"]-r[b]["switch"])
    return parts


def report(rows, variables):
    if (set(rows) != set(assignment_study.SEEDS if variables else SEEDS)
            or any(tuple(r["arms"]) != arms(variables) or s != r["seed"] for s,r in rows.items())):
        raise ValueError("need the entire registered comparison")
    costs = {k:sum(r["costs"][k] for r in rows.values()) for k in ("answers","calls","cpu_s")}
    costs["peak"] = max(r["costs"]["peak"] for r in rows.values())
    yield dict(metric="costs", **costs)
    for name in arms(variables):
        for dataset in EXPECTED:
            if dataset == "mixed" and name in ("refresh","refreshBlock"):
                continue
            for kind in (("rule",) if dataset == "mixed" else ("rule","alias")):
                sample = {s:r["arms"][name][dataset][kind] for s,r in rows.items()}
                yield dict(metric="responses", branch=name, dataset=dataset, kind=kind,
                           **summary(sample,dataset))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--variables", action="store_true")
    parser.add_argument("--cases", type=int)
    parser.add_argument("--world", choices=WORLDS)
    parser.add_argument("--arm")
    parser.add_argument("--dataset", choices=EXPECTED)
    args = parser.parse_args()
    starts = assignment_study.FIRST if args.variables else FIRST
    if args.cases is not None:
        seed, m, arm = args.cases, args.world or "12", args.arm or "AB"
        first = next((s for s in starts if s<=seed<s+3),None)
        if args.variables and seed == assignment_study.PRACTICE:
            first = seed
        if first is None or arm not in arms(args.variables):
            parser.error("unassigned case or arm")
        plan, data = block(args.folder,first,args.variables)
        entry = data[seed][arm][m]
        ds = args.dataset or "regular"
        if ds not in entry[1]:
            parser.error("no mixed names measured in the rehearsal arms")
        for record in cases(plan, seed, m, arm, entry, ds):
            print(json.dumps(record,allow_nan=False))
        return
    if args.world or args.arm or args.dataset:
        parser.error("select individual cases with --cases")
    rows = {}
    for start in starts:
        plan,data = block(args.folder,start,args.variables)
        for s,observations in data.items():
            rows[s] = compile_one(plan,s,observations)
    for row in report(rows, args.variables):
        print(json.dumps(row,allow_nan=False))


if __name__ == "__main__":
    main()
