"""Compare a neutral leading stimulus with equal prestimulus silence."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import dialog_word_delay_onset as o

t, d, w, r = o.t, o.d, o.w, o.r
# Keep the time of both letters, the question, every response and all
# update boundaries matched. No stimulus encodes the correct decision.
PATTERNS = (
    "plain-learn",
    "within-learn",
    "within-negative",
    "outer-learn",
    "spread-more",
    "spread-r10",
)
PREP = {"quiet": (1, ""), "cue": (1, "|"), "rest": (4, ""), "sustain": (4, "||||")}
ARMS = {f"{cfg}-{m}": (cfg, m) for cfg, m in product(PATTERNS, PREP)}
# Also allow comparisons with no lead-in on either branch in later studies.
PREP = {**PREP, "now": (0, "")}
STARTS = (0, 1, 2, 4, 8, 16, 32)
DELAYS = (0, 1, 2, 4, 8)


def prepare(s, arm):
    return program(s, *ARMS[arm])


def program(s, cfg, m):
    duration, lead = PREP[m]
    groups, seq, opts = o.a.plan(s, "spread-more" if cfg == "spread-r10" else cfg)
    if cfg == "spread-r10":
        opts[opts.index("--cell-gate") + 1] = "-10"
    if lead:

        def mark(q):
            return w.Case(lead + q.prompt, q.answer)

        groups = {k: [[mark(q) for q in g] for g in gs] for k, gs in groups.items()}
        seq = [tuple(mark(q) for q in batch) for batch in seq]
        if "--input-pauses" in opts:
            i = opts.index("--input-pauses") + 2
            opts[i] = opts[i].replace("2:", f"{2 + len(lead)}:")
    onsets = ",".join(str(v + duration - len(lead)) for v in STARTS[:3])
    return groups, seq, opts + ["--quiet-start", onsets, "1"]


def conditions(mode):
    count, lead = PREP[mode]
    # The zero-onset raw check is included even in arms trained after silence.
    yield "issued", tuple(sorted({0, *[a + count - len(lead) for a in STARTS]})), lead
    if lead:
        yield "removed", tuple(a + count for a in STARTS), ""


def one(root, binary, arm, seed, design=prepare, modes=ARMS):
    groups, seq, opts = design(seed, arm)
    run = d.b.run_graph(root, binary, arm, seed, groups, seq, opts, d.b.EPOCHS)
    run["probes"] = {
        k: o.probe(run, root, binary, starts, DELAYS, lead=lead)
        for k, starts, lead in conditions(modes[arm][1])
    }
    r.write(root / arm / str(seed) / "measurements.json.gz", run)
    return run


def train(root, binary, jobs, arms=ARMS, seeds=t.SEEDS, design=prepare):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        fs = [pool.submit(one, root, binary, k, s, design, arms) for s, k in product(seeds, arms)]
        return {"version": 1, "engine": w.engines.digest(binary), "runs": [q.result() for q in fs]}


def scores(data, arms=ARMS, seeds=t.SEEDS, design=prepare):
    rows = {}
    costs = []
    for (s, k), v in zip(product(seeds, arms), data["runs"], strict=True):
        groups, seq, opts = design(s, k)
        d.b.check_run(data, v, k, s, seq, opts, d.b.EPOCHS, groups)
        mode = arms[k][1]
        duration = PREP[mode][0]
        if set(v["probes"]) != {name for name, _, _ in conditions(mode)}:
            raise ValueError("unmatched control")
        for name, starts, lead in conditions(mode):
            obs = v["probes"][name]
            z = o.grid(v, obs, starts, DELAYS, lead=lead)
            rows[s, k, name] = {
                (a, n): z[a + duration - len(lead), n] for a, n in product(STARTS, DELAYS)
            }
            costs.append(obs["costs"])
    print("grid cpu,KiB", sum(a["cpu_s"] for a in costs), max(a["peak_rss_kib"] for a in costs))
    w.costs(data["runs"])
    return rows


def describe(data, arms=ARMS, seeds=t.SEEDS, design=prepare):
    rows = scores(data, arms, seeds, design)
    print(
        "arm replay independent-0 (0,1,2,4,8,16,32) all-0..2 fixed/near/all5 wide-onsets fixed/near"
    )
    for k, spec in arms.items():
        mode = spec[1]
        for name, _, _ in conditions(mode):
            grids = [rows[s, k, name] for s in seeds]
            pairs = (
                [((v,), (0,)) for v in STARTS]
                + [(STARTS[:3], u) for u in [(0,), DELAYS[:3], DELAYS]]
                + [(STARTS, u) for u in [(0,), DELAYS[:3]]]
            )
            print(k, name, *(sum(len(o.intersection(g, a, b)) for g in grids) for a, b in pairs))
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=3)
    v = cli.parse_args()
    if v.train:
        if not v.binary or v.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(v.archive, train(v.train, v.binary, v.jobs))
    describe(r.read(v.archive))
