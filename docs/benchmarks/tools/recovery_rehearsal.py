"""Descriptive effects of when the same A batches recur during B, in both grammars."""
from argparse import ArgumentParser
import json
from pathlib import Path

from recovery.confirmation import TARGETS
from recovery.intervals import estimate
from recovery_compile import joined

ARMS = ("AB", "refresh", "refreshBlock")
PAIRS = (("refresh", "refreshBlock"), ("refresh", "AB"), ("refreshBlock", "AB"))


def minus(a, b):
    return None if a is None or b is None else a - b


def fractions(counts):
    hits, total, full, groups = counts
    if not (0 <= full <= groups and 16*groups == total > 0
            and 16*full <= hits <= 15*groups+full):
        raise ValueError("inconsistent question and group counts")
    return hits/total, full/groups


def record(row, arm):
    """Keep the original A risk sets and the two absolute test outcomes separate."""
    initial = row["tests"]["A"]
    test = row["tests"][arm]
    b = row["b_tests"][arm]
    values = {}
    for task in TARGETS:
        ai, ag = fractions(test[task])
        bi, bg = fractions(b[task])
        prior = initial[task]
        fractions(prior)
        if test[task][1::2] != prior[1::2] or b[task][1::2] != prior[1::2]:
            raise ValueError("different panel sizes")
        for i, unit in enumerate(("items", "groups")):
            t = row["after"][arm][task][unit]
            n = prior[2*i]
            retained = t["retained"]
            end = test[task][2*i]
            if not (t["before"] == n and t["after"] == end and t["total"] == prior[2*i+1]
                    and max(0, n+end-t["total"]) <= retained <= min(n,end)
                    and t["rate"] == (retained/n if n else None)):
                raise ValueError("retention and absolute outcomes disagree")
            values[f"retained/{task}/{unit}"] = t["rate"]
        values.update({f"A/{task}/items":ai, f"A/{task}/groups":ag,
                       f"B/{task}/items":bi, f"B/{task}/groups":bg})
    for unit in ("items", "groups"):
        values["rule_minus_fact/"+unit] = minus(values["retained/rule/"+unit],
                                                values["retained/fact/"+unit])
    transfer = all(values["A/new-rule/"+unit] >= threshold
                   for unit, threshold in zip(("items","groups"), TARGETS["new-rule"], strict=True))
    learned = row["b_learn"][arm]
    if arm == "AB" and (transfer != row["eligible"]["transfer"]
                        or learned != row["eligible"]["learned_b"]
                        or values["rule_minus_fact/items"] != row["d1"]["items"]):
        raise ValueError("reference mismatch")
    values.update(learned_b=int(learned), transfer=int(transfer),
                  both=int(transfer and learned))
    return values


def rows_for(rows):
    return {s: {a:record(r,a) for a in ARMS} for s,r in rows.items()}


def report(rows):
    """Subtract within starts, never by subtracting unrelated confidence bounds."""
    data = rows_for(rows)
    acquired = {s for s,r in rows.items() if r["eligible"]["acquired"]}
    for key in data[min(data)]["AB"]:
        values = {a:{s:arms[a][key] for s,arms in data.items()} for a in ARMS}
        yield dict(metric=key,
                   arms={a:estimate(v) for a,v in values.items()},
                   contrast={a+"-minus-"+b:estimate({s:minus(values[a][s],values[b][s])
                                                     for s in rows}) for a,b in PAIRS})
    for a,b in PAIRS:
        cell = {str(i)+str(j):0 for i in (0,1) for j in (0,1)}
        for s in acquired:
            cell[str(data[s][a]["both"])+str(data[s][b]["both"])] += 1
        yield dict(metric="both_after_acquisition", first=a, second=b, n=len(acquired),
                   outcomes=cell, difference=estimate({s:data[s][a]["both"]-data[s][b]["both"]
                                                      for s in acquired}))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--variables", action="store_true")
    parser.add_argument("--all", action="store_true", help="one record per start instead of estimates")
    args = parser.parse_args()
    if args.variables:
        from recovery_assignment_compile import joined as load
    else:
        load = joined
    rows = load(args.folder, raw=args.folder)
    if args.all:
        for seed,arms in rows_for(rows).items():
            print(json.dumps(dict(seed=seed, acquired=rows[seed]["eligible"]["acquired"], arms=arms),
                             allow_nan=False))
    else:
        for item in report(rows):
            print(json.dumps(item, allow_nan=False))


if __name__ == "__main__":
    main()
