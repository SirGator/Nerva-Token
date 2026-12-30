"""Compare a single changed instruction with a swap of the two words during joint learning."""

from collections import Counter
from itertools import product

import dialog_word_serial_tempo as t

w, x, b = t.w, t.x, t.b
ORDERS = {"cue": (0, 1, 2, 3), "order": (0, 2, 1, 3)}
LOSS = ("assignment", "separate")
ARMS = tuple(f"{k}-{loss}" for k, loss in product(ORDERS, LOSS))
BASE = t.BASE.with_name("serial-tempo.json.gz")


def settings(seed, arm):
    args = t.settings(seed, "feedback")
    if arm == "feedback":
        return args
    if arm not in ARMS:
        raise ValueError("unrecognized role comparison")
    order, loss = arm.split("-")
    return args + [
        "--contrast-prefix",
        "3",
        "1",
        "1",
        "--contrast-loss",
        loss,
        "--contrast-order",
        ",".join(map(str, ORDERS[order])),
    ]


def one(root, binary, arm, seed):
    p, batches = t.direct(seed)
    return b.run_graph(root, binary, arm, seed, x.pool(p), batches, settings(seed, arm), x.EPOCHS)


def mass(batch):
    if len(batch) != 24:
        raise ValueError("expected six groups")
    total = 0
    for i in range(0, len(batch), 4):
        a, b, _c, _d = batch[i : i + 4]
        if (
            len(a.answer) != 4
            or b.answer == a.answer
            or tuple(batch[i : i + 4]) != x.block(a.answer[:-1], b.answer[:-1], "late")
        ):
            raise ValueError("the two comparisons need the same quartet")
        total += 2 * sum(u != v for u, v in zip(a.answer, b.answer, strict=True))
    return total


def validate_mass(rows, weights):
    start = 0
    for row in rows:
        stop = int(row["update"])
        span = weights[start:stop]
        if (
            not span
            or int(row["targets"]) != 96 * stop
            or int(row["interval_mass"]) != 96 * len(span) + sum(span)
        ):
            raise ValueError("wrong number of supervised comparisons")
        start = stop
    if start != len(weights) or sum(weights) != 144000:
        raise ValueError("expected all contrast updates")


def verify(data, base):
    if data["version"] != 1 or base["version"] != 1 or data["engine"] != base["engine"]:
        raise ValueError("different engine or archive")
    rows = {a: [] for a in ("feedback", *ARMS)}
    controls = [run for run in base["runs"] if run["arm"] == "feedback"]
    trials = iter(data["runs"])
    for seed, ref in zip(x.SEEDS, controls, strict=True):
        p, batches = t.direct(seed)
        weights = list(map(mass, batches))
        for arm, outputs in rows.items():
            run = ref if arm == "feedback" else next(trials)
            if any(run[k] != ref[k] for k in ("seed", "train", "plan")):
                raise ValueError("different examples or order")
            if arm != "feedback":
                validate_mass(run["curve"], weights)
            b.check_run(data, run, arm, seed, batches, settings(seed, arm), x.EPOCHS, x.pool(p))
            outputs.append(t.observations(run, p))
    if next(trials, None) is not None:
        raise ValueError("extra trial")
    return rows


def decision(by):
    def full(arm):
        return [v["complete"] for v in by[arm]]

    cue = full("cue-separate")
    known = sum(v["known"] for v in by["cue-separate"])
    return (
        x.assess(cue, known),
        x.effect(cue, full("order-separate")),
        x.effect(cue, full("feedback")),
    )


def equality(data):
    """Compare every exported model and answer, leaving training timings out."""
    results = {(r["seed"], r["arm"]): r for r in data["runs"]}
    return [
        (u["sha256"] == v["sha256"], u["outputs"] == v["outputs"])
        for seed in x.SEEDS
        for u, v in zip(
            results[seed, "cue-separate"]["observations"],
            results[seed, "order-separate"]["observations"],
            strict=True,
        )
    ]


def report(data):
    rows = verify(data, t.r.read(BASE))
    print("separate pairs with identical model and outputs", Counter(equality(data)))
    for arm, runs in rows.items():
        t.describe(arm, runs)
        z = sum((v[-1] for v in runs), Counter())
        print(arm, "full by shared positions", *[z["complete", k] for k in range(3)])
    print(
        "absolute, order, control", decision({k: [v[-1] for v in runs] for k, runs in rows.items()})
    )
    w.costs(data["runs"])


if __name__ == "__main__":
    t.main(report, arms=ARMS, run=one)
