"""Repeat late selection without changing developmental exposure or the vocabulary."""

from itertools import product

import dialog_word_serial_duration as duration
import dialog_word_serial_roles as roles

w, b, x, t = roles.w, roles.b, roles.x, roles.t
ARMS = ("feedback", "cue-separate", "plastic", "wide")
CYCLES = 4
EPOCHS = x.EPOCHS * CYCLES
BASES = {"feedback": roles.BASE, "cue-separate": roles.BASE.with_name("serial-roles.json.gz")}


def settings(seed, arm):
    if arm not in ARMS:
        raise ValueError("unrecognized extension")
    args = roles.settings(seed, "cue-separate" if arm == "cue-separate" else "feedback")
    args[0] = str(EPOCHS)
    if arm == "wide":
        args[3] = "64"
    if arm == "plastic":
        args[8] = "plastic"
    return args + ["--phase-ends", str(x.UPDATES), str(2 * x.UPDATES)]


def one(root, engine, arm, seed):
    p, batches = t.direct(seed)
    return b.run_graph(
        root, engine, arm, seed, x.pool(p), batches * CYCLES, settings(seed, arm), EPOCHS
    )


def check_curve(curve, arm, weights, dimensions=None):
    if dimensions is None:
        dimensions = (86, 1329) if arm == "wide" else (54, 945)
    start = 0
    contrasted = arm == "cue-separate"
    for row in curve:
        stop = int(row["update"])
        phase = (
            "Development"
            if stop <= x.UPDATES
            else "Consolidation"
            if stop <= 2 * x.UPDATES
            else "FineTuning"
        )
        if (
            not start < stop <= len(weights)
            or int(row["targets"]) != 96 * stop
            or int(row["transitions"]) != 264 * stop
            or row["phase"] != phase
        ):
            raise ValueError("changed schedule or exposure")
        if contrasted and int(row["interval_mass"]) != 96 * (stop - start) + sum(
            weights[start:stop]
        ):
            raise ValueError("wrong number of comparisons")
        if arm != "plastic" and (
            (int(row["neurons"]), int(row["edges"])) != dimensions
            or any(int(row[k]) for k in ("born", "relays", "formed", "pruned", "retired"))
        ):
            raise ValueError("fixed topology changed")
        start = stop
    if start != EPOCHS * x.UPDATES or start != len(weights) or sum(weights) != CYCLES * 144000:
        raise ValueError("incomplete practice schedule")


def verify(data):
    if data["version"] != 1:
        raise ValueError("unsupported schema")
    previous = {}
    for arm, path in BASES.items():
        ref = t.r.read(path)
        if ref["version"] != 1 or ref["engine"] != data["engine"]:
            raise ValueError("changed program")
        old = [v for v in ref["runs"] if v["arm"] == arm]
        if [v["seed"] for v in old] != list(x.SEEDS):
            raise ValueError("incomplete reference")
        previous[arm] = {v["seed"]: v for v in old}

    rows = {a: [] for a in ARMS}
    for (seed, arm), run in zip(product(x.SEEDS, ARMS), data["runs"], strict=True):
        if arm == ARMS[0]:
            p, direct = t.direct(seed)
            plan = direct * CYCLES
            weights = list(map(roles.mass, direct)) * CYCLES
        if arm in previous:
            duration.prefix(run, previous[arm][seed])
        if any(o["engine_sha256"] != data["engine"] for o in run["observations"]):
            raise ValueError("different evaluation runtime")
        b.check_run(data, run, arm, seed, plan, settings(seed, arm), EPOCHS, x.pool(p))
        check_curve(run["curve"], arm, weights)
        rows[arm].append(t.observations(run, p))
    return rows


def decision(new, old):
    if len(new) != len(x.SEEDS) or len(old) != len(new):
        raise ValueError("incomplete comparison")
    novel = [v["complete"] for v in new]
    known = sum(v["known"] for v in new)
    delta, gain = x.effect(novel, [v["complete"] for v in old])
    change = known - sum(v["known"] for v in old)
    return x.assess(novel, known), delta, change, gain, gain and change >= -354


def report(data):
    by = verify(data)
    for arm, runs in by.items():
        t.describe(arm, runs)
        ref = (
            [v[x.EPOCHS - 1] for v in runs]
            if arm == "feedback"
            else [v[-1] for v in by["feedback"]]
        )
        print(
            arm,
            "absolute, changes, known gain, benefit, with retention",
            decision([v[-1] for v in runs], ref),
        )
        trials = [r for r in data["runs"] if r["arm"] == arm]
        for trial in trials:
            z = trial["curve"][-1]
            print(
                arm,
                trial["seed"],
                "neurons edges born relays formed pruned retired",
                *[
                    z[k]
                    for k in ("neurons", "edges", "born", "relays", "formed", "pruned", "retired")
                ],
            )
        w.costs(trials)


if __name__ == "__main__":
    t.main(report, arms=ARMS, run=one)
