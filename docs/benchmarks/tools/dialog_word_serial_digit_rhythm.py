"""Cross the stimulus spacing with two core sizes, rechecking prior weight exports."""

from itertools import product

import dialog_word_serial_digit_clock as c

d = c.d
WIDTHS = (32, 64)
GAPS = {"spaced": (1, 4), "spread": (2, 0), "regular": (2, 2)}
ARMS = {f"{label}-{width}": (label, width) for width, label in product(WIDTHS, GAPS)}
REFERENCE = c.BASE.with_name("serial-digit-clock.json.gz")


def times(label):
    gap, delay = GAPS[label]
    return tuple(5 + gap * 4 + delay + 3 * k for k in range(5))


def settings(seed, arm):
    label, width = ARMS[arm]
    gap, delay = GAPS[label]
    args = d.settings(seed, "swap")
    args[3] = str(width)
    i = args.index("--response-wait")
    args[i : i + 2] = ["--response-wait", str(delay)] if delay else []
    return args + ["--input-pauses", "uniform", str(gap), "1"]


def one(root, engine, arm, seed):
    groups = d.panel(seed)
    label, _ = ARMS[arm]
    return d.b.run_graph(
        root,
        engine,
        arm,
        seed,
        groups,
        d.batches(groups, seed),
        settings(seed, arm),
        d.EPOCHS,
        d.SYMBOLS,
        input_wait=GAPS[label][0],
    )


def compare_exports(run, ref):
    if any(run[key] != ref[key] for key in ("seed", "train", "plan", "final")):
        raise ValueError("unmatched control training")
    for a, b in zip(run["observations"], ref["observations"], strict=True):
        if any(a[k] != b[k] for k in ("options", "sha256", "outputs", "questions")):
            raise ValueError("different reply or weights under equivalent options")


def verify(data):
    base = d.t.r.read(REFERENCE)
    if base["version"] != 1 or data["version"] != 1:
        raise ValueError("unknown archive")
    controls = [run for run in base["runs"] if run["arm"] == "spaced"]
    rows = {k: [] for k in ARMS}
    runs = iter(data["runs"])
    for seed, ref in zip(d.SEEDS, controls, strict=True):
        groups = d.panel(seed)
        plan = d.batches(groups, seed)
        d.b.check_run(
            base,
            ref,
            "spaced",
            seed,
            plan,
            c.settings(seed, "spaced"),
            d.EPOCHS,
            groups,
            d.SYMBOLS,
            input_wait=1,
        )
        for arm, (label, width) in ARMS.items():
            run = next(runs)
            d.b.check_run(
                data,
                run,
                arm,
                seed,
                plan,
                settings(seed, arm),
                d.EPOCHS,
                groups,
                d.SYMBOLS,
                input_wait=GAPS[label][0],
            )
            d.curve(run["curve"], "swap")
            if any(
                (int(s["neurons"]), int(s["edges"])) != (24 + width, 612 + 12 * width)
                for s in run["curve"]
            ):
                raise ValueError("graph budget changed")
            if arm == "spaced-32":
                compare_exports(run, ref)
            rows[arm].append(d.observe(run, groups))
    if next(runs, None) is not None:
        raise ValueError("extra trial")
    return rows


def report(data):
    final = {a: d.describe(a, runs) for a, runs in verify(data).items()}
    for label in GAPS:
        print("wide", label, c.benefit(final[f"{label}-64"], final[f"{label}-32"]))
    delta = {}
    for width in WIDTHS:
        ref, trial, uniform = [final[f"{label}-{width}"] for label in GAPS]
        result = c.benefit(trial, ref)
        delta[width] = sum(result[0])
        print("spread", width, result)
        print("regular", width, c.benefit(uniform, trial))
    print("spacing gain at 64 minus 32", delta[64] - delta[32])
    for arm, (label, _) in ARMS.items():
        print(arm, "ticks", 192000 * times(label)[-1])
        d.w.costs([r for r in data["runs"] if r["arm"] == arm])


if __name__ == "__main__":
    d.t.main(report, arms=tuple(ARMS), seeds=d.SEEDS, run=one)
