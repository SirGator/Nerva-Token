"""Separate changes in contact budget from changes in width for selection of two words."""

import dialog_word_serial_rehearsal as e

SIZES = {"small": (64, 18), "wide": (64, 24), "sparse": (100, 18), "dense": (100, 24)}
ARMS = tuple(name for name in SIZES if name != "wide")
BASE = e.roles.BASE.with_name("serial-rehearsal.json.gz")


def dimensions(arm):
    n, d = SIZES[arm]
    v = len(e.w.SYMBOLS)
    return 2 * v + n, v * (2 * d + (d + 7) // 8) + n * ((d + 1) // 2)


def settings(seed, arm):
    args = e.settings(seed, "wide")
    args[3:5] = map(str, SIZES[arm])
    return args


def one(root, binary, arm, seed):
    parts, batches = e.t.direct(seed)
    return e.b.run_graph(
        root, binary, arm, seed, e.x.pool(parts), batches * e.CYCLES, settings(seed, arm), e.EPOCHS
    )


def verify(data):
    previous = e.t.r.read(BASE)
    if previous["version"] != 1 or data["version"] != 1 or previous["engine"] != data["engine"]:
        raise ValueError("unmatched runtime")
    trials = iter(data["runs"])
    controls = [u for u in previous["runs"] if u["arm"] == "wide"]
    rows = {arm: [] for arm in SIZES}
    for ref, seed in zip(controls, e.x.SEEDS, strict=True):
        parts, direct = e.t.direct(seed)
        weights = list(map(e.roles.mass, direct)) * e.CYCLES
        plan = direct * e.CYCLES
        for arm in SIZES:
            run = ref if arm == "wide" else next(trials)
            if any(run[key] != ref[key] for key in ("seed", "train", "plan")):
                raise ValueError("changed training schedule")
            e.b.check_run(
                data, run, arm, seed, plan, settings(seed, arm), e.EPOCHS, e.x.pool(parts)
            )
            e.check_curve(run["curve"], arm, weights, dimensions(arm))
            rows[arm].append(e.t.observations(run, parts))
    if next(trials, None) is not None:
        raise ValueError("unexpected extra graph")
    return rows


def effects(counts):
    low = counts["sparse"] - counts["small"]
    high = counts["dense"] - counts["wide"]
    return low, high, high - low


def report(data):
    by = verify(data)
    final = {}
    for arm, runs in by.items():
        e.t.describe(arm, runs)
        final[arm] = [s[-1] for s in runs]
        if arm != "wide":
            e.w.costs([r for r in data["runs"] if r["arm"] == arm])
    print("equal contact budget", e.decision(final["sparse"], final["wide"]))
    for label in ("complete", "known", "first", "second"):
        outcomes = {arm: sum(r[label] for r in results) for arm, results in final.items()}
        print(label, "width at k=18, k=24, interaction", *effects(outcomes))


if __name__ == "__main__":
    e.t.main(report, arms=ARMS, run=one)
