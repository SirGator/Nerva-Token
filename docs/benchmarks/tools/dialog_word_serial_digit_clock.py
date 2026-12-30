"""Vary spacing between four input digits while holding decision times fixed."""

import dialog_word_serial_digits as d

CLOCKS = {
    "swap": (1, 0, 8, 2),
    "short": (1, 0, 4, 2),
    "spaced": (1, 1, 4, 2),
    "extended": (1, 1, 8, 2),
    "held": (2, 0, 3, 1),
}
ARMS = tuple(CLOCKS)[1:]
BASE = d.t.BASE.with_name("serial-digits.json.gz")


def times(arm):
    period, gap, wait, reply = CLOCKS[arm]
    start = period * 5 + gap * 4 + wait
    return tuple(start + (period + reply) * k for k in range(5))


def settings(seed, arm):
    period, gap, wait, reply = CLOCKS[arm]
    args = d.settings(seed, "swap")
    args[5] = str(period)
    args[args.index("--response-wait") + 1] = str(wait)
    args[args.index("--output-wait") + 1] = str(reply)
    if gap:
        args += ["--input-pauses", "even", "4", "1"]
    return args


def one(root, engine, arm, seed):
    groups = d.panel(seed)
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
        input_wait=CLOCKS[arm][1],
    )


def verify(data):
    base = d.t.r.read(BASE)
    if data["version"] != 1 or base["version"] != 1 or data["engine"] != base["engine"]:
        raise ValueError("unmatched runtime")
    trials = iter(data["runs"])
    controls = [run for run in base["runs"] if run["arm"] == "swap"]
    rows = {a: [] for a in CLOCKS}
    for ref, seed in zip(controls, d.SEEDS, strict=True):
        groups = d.panel(seed)
        plan = d.batches(groups, seed)
        for arm, out in rows.items():
            run = ref if arm == "swap" else next(trials)
            if any(run[k] != ref[k] for k in ("seed", "train", "plan")):
                raise ValueError("changed exercises")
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
                input_wait=CLOCKS[arm][1],
            )
            d.curve(run["curve"], "swap")
            out.append(d.observe(run, groups))
    if next(trials, None) is not None:
        raise ValueError("extra trial")
    return rows


def benefit(first, second):
    pairs = list(zip(first, second, strict=True))
    delta = [a["correct"] - c["correct"] for a, c in pairs]
    known = sum(a["known"] - c["known"] for a, c in pairs)
    return (
        delta,
        known,
        len(pairs) == 4 and sum(delta) >= 800 and sum(x > 0 for x in delta) >= 3 and known >= -400,
    )


def report(data):
    rows = verify(data)
    final = {a: d.describe(a, r) for a, r in rows.items()}
    for a, c in (("spaced", "swap"), ("spaced", "short"), ("extended", "swap"), ("held", "spaced")):
        print(a, c, benefit(final[a], final[c]))
    for arm in ARMS:
        print(arm, "ticks", 192000 * times(arm)[-1])
        d.w.costs([run for run in data["runs"] if run["arm"] == arm])


if __name__ == "__main__":
    d.t.main(report, arms=ARMS, seeds=d.SEEDS, run=one)
