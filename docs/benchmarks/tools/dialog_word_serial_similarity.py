"""Control the order and composition of otherwise identical exercises in development."""

from collections import Counter

import dialog_word_serial_rehearsal as e

t, w, b, x = e.t, e.w, e.b, e.x
ARMS = ("similar", "different", "shuffled")
SIZES = (1050, 630, 90)


def similarity(group):
    a, z = (q.answer[:-1] for q in group[:2])
    if len(a) != 3 or x.block(a, z, "late") != group:
        raise ValueError("unmatched late selection")
    return sum(i == j for i, j in zip(a, z, strict=True))


def plans(seed):
    p, baseline = t.direct(seed)
    buckets = [[], [], []]
    for g in p["known"]:
        buckets[similarity(g)].append(g)
    if tuple(map(len, buckets)) != SIZES:
        raise ValueError("unexpected similarity classes")
    a, b0, c = [
        b.batches_for(rows, seed, f"aligned/{k}", len(rows) * 4 // 6)
        for k, rows in enumerate(buckets)
    ]
    first = c + b0 + a
    tail = baseline[x.UPDATES :]
    if Counter(q for batch in first for q in batch) != Counter(
        q for batch in baseline[: x.UPDATES] for q in batch
    ):
        raise ValueError("presentations differ")
    return p, {
        "similar": first + tail,
        "different": a + b0 + c + tail,
        "shuffled": w.arrange(first, seed, "aligned/mix") + tail,
        "feedback": baseline,
    }


def one(root, engine, arm, seed):
    p, trials = plans(seed)
    return b.run_graph(
        root, engine, arm, seed, x.pool(p), trials[arm], t.settings(seed, "feedback"), x.EPOCHS
    )


def verify(data):
    base = t.r.read(e.roles.BASE)
    if data["version"] != 1 or base["version"] != 1 or data["engine"] != base["engine"]:
        raise ValueError("changed program or incompatible archive")
    rows = {a: [] for a in (*ARMS, "feedback")}
    controls = [run for run in base["runs"] if run["arm"] == "feedback"]
    trials = iter(data["runs"])
    for seed, ref in zip(x.SEEDS, controls, strict=True):
        p, design = plans(seed)
        for arm, results in rows.items():
            run = ref if arm == "feedback" else next(trials)
            b.check_run(
                data, run, arm, seed, design[arm], t.settings(seed, "feedback"), x.EPOCHS, x.pool(p)
            )
            if any(row["engine_sha256"] != data["engine"] for row in run["observations"]):
                raise ValueError("different evaluation runtime")
            results.append(t.observations(run, p))
    if next(trials, None) is not None:
        raise ValueError("extra trial")
    return rows


def report(data):
    rows = verify(data)
    for arm, runs in rows.items():
        t.describe(arm, runs)
        z = sum((v[-1] for v in runs), Counter())
        print(arm, "full by shared positions", *[z["complete", k] for k in range(3)])
    for arm in ("shuffled", "different", "feedback"):
        comparison = e.decision([v[-1] for v in rows["similar"]], [v[-1] for v in rows[arm]])
        print(
            "similar vs", arm, "absolute, changes, known gain, benefit, with retention", comparison
        )
    w.costs(data["runs"])


if __name__ == "__main__":
    t.main(report, arms=ARMS, run=one)
