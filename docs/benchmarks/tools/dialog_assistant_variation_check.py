"""Confirm the transfer to simple expressions across independent paired starts."""

import argparse
from collections import Counter
from pathlib import Path

import dialog_assistant_variation as v

b = v.b
ARMS = ("simple", "extended")
SEEDS = range(17101, 17107)


def schedule():
    for index, seed in enumerate(SEEDS):
        for arm in ARMS if index % 2 == 0 else ARMS[::-1]:
            yield arm, seed


def signature(record, arm, seed):
    r = record["training"]
    if r["arm"] != arm or r["seed"] != seed:
        raise ValueError("unmatched treatment")
    return (
        r["meta"]["engine_sha256"],
        r["meta"]["settings"],
        [[x[k] for k in ("update", "phase", "transitions", "targets")] for x in r["curve"]],
    )


def summary(result, record):
    old, fresh, (_, totals, joint) = result
    values = Counter()
    for task in v.d.TASKS:
        values[f"{task}-single"] = old[task][0]
        values[f"{task}-all4"] = old[task][6]
        values[f"{task}-all16"] = old[task][7]
        values[f"{task}-both"] = fresh[task][2]
    values["eight"] = sum(joint.values())
    for name in ("pair", "phrase", "new", "read"):
        values[name] = totals[name]["right"]
    z = record["training"]
    values["old60"] = v.trainer.assistant_eval.metrics(z["stages"][-1]["external"])["correct"]
    return values


def cost(record):
    r = record["training"]
    m = r["meta"]
    trials = [*r["stages"], record["test"]["probe"], record["extra"]]
    return (
        m["elapsed_s"],
        m["cpu_s"],
        sum(x["elapsed_s"] for x in trials),
        sum(x["cpu_s"] for x in trials),
        max(x["peak_rss_kib"] for x in [m, *trials]),
        m["sampled_peak_mib"],
    )


def gains(by, key):
    return [b[key] - a[key] for a, b in zip(by["simple"], by["extended"], strict=True)]


def criteria(by):
    delta = gains(by, "expression-all4")
    other = gains(by, "expression-both")
    if len(delta) != len(SEEDS):
        raise ValueError("incomplete seed grid")
    return (
        sum(delta) >= 72
        and sum(n > 0 for n in delta) >= 5
        and sum(gains(by, "expression-single")) >= -30,
        sum(other) >= 48 and sum(n > 0 for n in other) >= 5,
    )


def verify_pair(folder, data, seed):
    out = {}
    base = None
    for arm in ARMS:
        record = b.read(folder / f"variation-{arm}-{seed}.json.gz")
        key = signature(record, arm, seed)
        if base is not None and key != base:
            raise ValueError("different engine, settings or timing")
        base = key
        values = summary(v.report(record, data), record)
        out[arm] = (values, cost(record))
    return key[0], out


def report(folder, data):
    by = {arm: [] for arm in ARMS}
    costs = {arm: [] for arm in ARMS}
    engine = None
    for seed in SEEDS:
        current, out = verify_pair(folder, data, seed)
        if engine is not None and engine != current:
            raise ValueError("changed engine")
        engine = current
        for arm, (values, res) in out.items():
            by[arm].append(values)
            costs[arm].append(res)
            print(
                "endpoint",
                seed,
                arm,
                values["expression-all4"],
                values["expression-all16"],
                values["expression-both"],
                values["expression-single"],
            )
    for arm in ARMS:
        print(arm, "totals", dict(sum(by[arm], Counter())))
        print(
            arm,
            "costs",
            *[
                round((sum if i < 4 else max)(column), 3)
                for i, column in enumerate(zip(*costs[arm], strict=True))
            ],
        )
    print("differences", gains(by, "expression-all4"), gains(by, "expression-both"))
    print("criteria", *criteria(by))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--pilot-only", action="store_true")
    args = cli.parse_args()
    if args.pilot_only:
        print("pilot", verify_pair(args.folder, args.data, v.trainer.SEED)[1])
    else:
        report(args.folder, args.data)
