"""Report the preregistered means, sensitivity analyses and risk sets at fixed sample size."""
from argparse import ArgumentParser
import json
from pathlib import Path

from recovery.confirmation import SEEDS, SOURCES, TARGETS
from recovery.intervals import decide, estimate
from recovery_compile import joined


def paired(rows, effect, *, coverage=.95):
    return estimate({s:effect(r) for s, r in rows.items()}, coverage=coverage)


def select(rows, *keys):
    return {s:r for s, r in rows.items() if all(r["eligible"][k] for k in keys)}


def principal(rows):
    if set(rows) != set(SEEDS):
        raise ValueError("the primary report needs the complete registered sample")
    return paired_contrasts(rows)


def paired_contrasts(rows):
    """Same paired estimands in both grammars, after checking the relevant cohort."""
    acquired = select(rows, "acquired")
    learned = select(acquired, "learned_b")
    lost = select(learned, "lost")
    both = select(learned, "transfer")
    history = select(rows, "learned_b")
    d1 = paired(rows, lambda r:r["d1"]["items"], coverage=.975)
    d2 = paired(rows, lambda r:r["d2"]["wait"], coverage=.975)
    for result, threshold in ((d1, .10), (d2, 1536)):
        result.update(bound=threshold, **decide(result["interval"], threshold))
    extra = {}
    for key, subset in (("learned_b", history), ("both_acquired", learned),
                        ("acquired_lost_and_b", lost)):
        extra[key] = dict(d1=paired(subset, lambda r:r["d1"]["items"]),
                          d2=paired(subset, lambda r:r["d2"]["wait"]))
    extra["strata"] = {}
    for key in ("higher_fact", "within_half", "higher_rule"):
        extra["strata"][key] = dict(
            effect=paired(rows, lambda r:r["d1"]["strata"][key]["difference"]),
            pairs=sum(r["d1"]["strata"][key]["n"] for r in rows.values()))
    for key in ("items_joint", "groups", "groups_joint"):
        extra[key] = paired(rows, lambda r:r["d1"][key])
    for key in ("items", "groups", "start", "group_start", "gain", "group_gain"):
        extra["d2_" + key] = paired(rows, lambda r:r["d2"][key])
    for key in ("start", "group_start", "both"):
        subset = {s:r for s, r in rows.items() if (all(r["d2"]["matched"].values()) if key == "both"
                  else r["d2"]["matched"][key])}
        extra["matched_" + key] = dict(
            wait=paired(subset, lambda r:r["d2"]["wait"]),
            gain=paired(subset, lambda r:r["d2"]["gain"]),
            group_gain=paired(subset, lambda r:r["d2"]["group_gain"]))
    for src in SOURCES:
        extra["v_" + src] = paired(rows, lambda r:r["d2"]["by_source"][src]["wait"])
    flags = {k:{t:sum(r["statuses"][k][t] for r in rows.values())
                for t in ("start","end","loss","test")} for k in TARGETS}
    units = [dict(seed=s, **r["eligible"], d1=r["d1"]["items"], d2=r["d2"]["wait"],
                  matched=r["d2"]["matched"]["start"], joint=r["d1"]["items_joint"],
                  close=r["d1"]["strata"]["within_half"]["difference"],
                  times={src:[r["short"][src][k]["examples"] for k in ("unseen","untrained")]
                         for src in SOURCES}) for s, r in sorted(rows.items())]
    return dict(n=len(rows), acquired=len(acquired), learned_b=len(history),
                both_acquired=len(learned), acquired_lost_and_b=len(lost),
                retained_and_b=len(both), above_half=2*len(both)>len(acquired),
                statuses=flags, d1=d1, d2=d2, sensitivity=extra, starts=units)

def endpoint(rows):
    for name in rows[SEEDS[0]]["tests"]:
        for domain, key in (("current", "tests"), ("B", "b_tests")):
            if name not in rows[SEEDS[0]][key]:
                continue
            for task in TARGETS:
                scores = {s:r[key][name][task] for s, r in rows.items()}
                yield dict(name=name, domain=domain, task=task,
                           items=paired(scores, lambda v:v[0]/v[1]),
                           groups=paired(scores, lambda v:v[2]/v[3]))


def speed(rows):
    for length in ("short", "long"):
        groups = rows[SEEDS[0]][length]
        for branch, tasks in groups.items():
            for task in tasks:
                sample = {s:r[length][branch][task] for s, r in rows.items()}
                measures = ("examples", "start", "end", "auc", "group_auc", "groups",
                            "group_start", "gain", "group_gain", "saved", "relative")
                yield dict(curve=length, name=branch, task=task,
                           reached=sum(x["observed"] for x in sample.values()),
                           horizon=sample[SEEDS[0]]["horizon"],
                           **{key: paired(sample, lambda r:r[key]) for key in measures})


def transitions(rows):
    for domain, key in (("A", "after"), ("B", "after_b")):
        for branch in rows[SEEDS[0]][key]:
            for task in TARGETS:
                for unit in ("items", "groups"):
                    scores = {s:r[key][branch][task][unit] for s, r in rows.items()}
                    yield dict(domain=domain, name=branch, task=task, unit=unit,
                               retention=paired(scores, lambda x:x["rate"]),
                               **{k:sum(r[k] for r in scores.values())
                                  for k in ("retained", "lost", "gained", "missed", "total")})


def aligned(rows, field, keys):
    """Match diagnostic records by their labels independently of file ordering."""
    table = {}
    for seed, row in rows.items():
        for point in row[field]:
            key = tuple(point.get(k) for k in keys)
            group = table.setdefault(key, {})
            if seed in group:
                raise ValueError(f"duplicate diagnostic {key}")
            group[seed] = point
    for key, sample in table.items():
        if sample.keys() != rows.keys():
            raise ValueError(f"missing diagnostic {key}")
        yield {k:v for k,v in zip(keys,key) if v is not None}, sample


def fraction(rows, num, den):
    return paired(rows, lambda r:r[num]/r[den] if r[den] else None)


def interventions(rows):
    for labels, sample in aligned(rows, "interventions", ("source", "condition", "task", "unit")):
        yield dict(**labels, recovery=fraction(sample, "returned", "lost"),
                   accuracy=fraction(sample, "final", "total"),
                   harm=fraction(sample, "collateral", "after"),
                   **{key:sum(r[key] for r in sample.values())
                      for key in ("kept", "returned", "kept_gain", "first_hit", "lost", "collateral",
                                  "before", "after", "final", "total")})


def probes(rows):
    keys = ("metric", "source", "method", "kind", "task", "unit")
    for labels, sample in aligned(rows, "probes", keys):
        match labels["metric"]:
            case "final":
                yield dict(**labels, items=fraction(sample, "correct", "total"),
                           groups=fraction(sample, "complete", "pairs"))
            case "signals":
                yield dict(**labels, groups=fraction(sample, "groups", "total_groups"),
                           **{k:fraction(sample, k, "n")
                              for k in ("native","first","binary","probe","random")},
                           **{k:paired(sample, lambda r:r[k]) for k in ("margin","stop_margin")})
            case "dose":
                steps = sample[SEEDS[0]]["doses"]
                if any(r["doses"] != steps for r in sample.values()):
                    raise ValueError("unmatched dose grid")
                below = {str(x):sum(r["below"] == x for r in sample.values()) for x in steps[1:]}
                uncrossed = sum(r["initial"]>0 and r["below"] is None for r in sample.values())
                yield dict(**labels, doses=steps, below=below, uncrossed=uncrossed,
                           auc=paired(sample, lambda r:r["auc"]),
                           curve=[paired(sample, lambda r:r["values"][i]) for i in range(len(steps))])
            case _:
                raise ValueError("unknown probe")


def cross(rows):
    for labels, sample in aligned(rows, "cross", ("source", "label")):
        yield dict(**labels, items=paired(sample, lambda r:(r["left"]+r["right"])/r["total"]),
                   left=paired(sample, lambda r:2*r["left"]/r["total"]),
                   right=paired(sample, lambda r:2*r["right"]/r["total"]),
                   groups=fraction(sample, "complete", "pairs"))


TABLES = dict(endpoints=endpoint, speed=speed, transitions=transitions,
              interventions=interventions, probes=probes, cross=cross)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="directory with the eight summary archives")
    parser.add_argument("--raw", type=Path, help="also check all input archive digests")
    parser.add_argument("--table", choices=TABLES, help="output selected descriptive table as JSON Lines")
    parser.add_argument("--task", help="restrict a descriptive table to one task")
    args = parser.parse_args()
    rows = joined(args.folder, raw=args.raw)
    if args.table:
        for line in TABLES[args.table](rows):
            if args.task is None or line.get("task") == args.task:
                print(json.dumps(line, allow_nan=False))
    elif args.task:
        parser.error("--task requires --table")
    else:
        print(json.dumps(principal(rows), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
