"""Vary prestimulus activity and the interstimulus interval independently."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import dialog_word_delay_parameters as a

t, d, r, w = a.t, a.t.d, a.r, a.w
ONSET = (0, 1, 2, 4, 8)
SILENCE = tuple(range(9))
PLANS = {
    "none": ((0,), 1),
    "start": ((1,), 1),
    "near": ((0, 1, 2), 1),
    "edge": ((0, 2), 1),
    "later": ((0, 2, 4), 1225),
    "far": ((0, 2, 4, 4, 6, 8), 1),
    "warm": ((4,), 1),
    "full": ((0, 1, 2, 4, 8, 9), 1),
}
CONFIG = ("spread-more", "spread-learn", "within-negative", "outer-learn")
ARMS = {f"{kind}-{pre}": (kind, pre) for kind, pre in product(CONFIG, PLANS)}


def plan(s, arm):
    cfg, name = ARMS[arm]
    groups, seq, opts = a.plan(s, cfg)
    values, start = PLANS[name]
    if name != "none":
        opts += ["--quiet-start", ",".join(map(str, values)), str(start)]
    return groups, seq, opts


def onset_budget(name):
    values, start = PLANS[name]
    k, j = divmod(2449 - start, len(values))
    if j or k <= 0:
        raise ValueError("unbalanced onset block")
    return k * sum(values) * 24


def requests(groups, starts=ONSET, delays=SILENCE, *, lead=""):
    qs = d.b.questions({"novel": groups})
    for start, n, q in product(starts, delays, qs):
        left, right = lead + q.prompt[:2], q.prompt[2:]
        yield (
            start,
            n,
            q,
            f"{left.encode().hex()}\t{n}\tintact\t{right.encode().hex()}\tonset={start}\tgenerate=2\n",
        )


def probe(run, root, binary, starts=ONSET, delays=SILENCE, *, lead="", block=None):
    seed = run["seed"]
    path = root / run["arm"] / str(seed) / "model.nvt"
    if w.engines.digest(path) != run["final"]:
        raise ValueError("modified checkpoint")
    panel = list(requests(d.e.panel(seed)["novel"], starts, delays, lead=lead))

    def pack(stream):
        data = bytearray()
        for (start, n, q, _), line in zip(panel, stream, strict=True):
            step, *ids = map(int, line.split())
            if (
                step != len(q.prompt) + len(lead) + 2 + start + n
                or len(ids) != 2
                or any(i not in range(11) for i in ids)
            ):
                raise ValueError("wrong physical clock or answer")
            data.extend(d.PAIR.pack(*ids))
        return bytes(data)

    flag = [] if block is None else ["--block-contacts", block]
    outcome = d.paths.replay(
        [binary, "timeline", path, *flag, "--response-wait", "2"],
        "".join(q[-1] for q in panel),
        pack,
    )
    if block is not None:
        outcome["block"] = block
    return dict(seed=seed, arm=run["arm"], sha256=run["final"], **outcome)


def one(root, binary, arm, seed):
    groups, seq, opts = plan(seed, arm)
    run = d.b.run_graph(root, binary, arm, seed, groups, seq, opts, d.b.EPOCHS)
    run["grid"] = probe(run, root, binary)
    r.write(root / arm / str(seed) / "measurements.json.gz", run)
    return run


def train(root, binary, jobs):
    root.mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        fs = [pool.submit(one, root, binary, k, s) for s, k in product(t.SEEDS, ARMS)]
        return {"version": 1, "engine": w.engines.digest(binary), "runs": [q.result() for q in fs]}


def grid(run, obs, starts=ONSET, delays=SILENCE, *, lead="", block=None):
    if block != obs.get("block"):
        raise ValueError("unexpected blocked contacts")
    seed = run["seed"]
    if (obs["seed"], obs["arm"], obs["sha256"]) != (seed, run["arm"], run["final"]):
        raise ValueError("mismatched grid")
    groups = d.e.panel(seed)
    qs = list(requests(groups["novel"], starts, delays, lead=lead))
    vals = d.paths.unpack(obs, d.PAIR, "".join(q[-1] for q in qs))
    if block is None and 0 in starts and 0 in delays:
        qs0 = [w.Case(lead + q.prompt, q.answer) for q in d.b.questions(groups)]
        expected = w.decode(run["observations"][-1], qs0)
    outputs = {}
    for (start, n, q, _), ids in zip(qs, vals, strict=True):
        if any(i >= len(w.SYMBOLS) for i in ids):
            raise ValueError("unrecognized output")
        reply = "".join(w.SYMBOLS[i] for i in ids)
        if block is None and (start, n) == (0, 0) and reply != expected[lead + q.prompt]:
            raise ValueError("standard generation changed")
        outputs.setdefault((start, n), {})[q.prompt] = reply
    return {key: d.assess(groups["novel"], y)[0] for key, y in outputs.items()}


def intersection(scores, starts, spans):
    return set.intersection(*(scores[a, b] for a, b in product(starts, spans)))


def describe(source, prior):
    controls = {(run["seed"], run["arm"]): run for run in prior["runs"]}
    results = {}
    for (seed, arm), v in zip(product(t.SEEDS, ARMS), source["runs"], strict=True):
        groups, seq, opts = plan(seed, arm)
        d.b.check_run(source, v, arm, seed, seq, opts, d.b.EPOCHS, groups)
        cfg, name = ARMS[arm]
        ref = controls[seed, cfg]
        if (v["train"], v["plan"]) != (ref["train"], ref["plan"]):
            raise ValueError("changed prompts")
        if name == "none" and v["final"] != ref["final"]:
            raise ValueError("unmatched control")
        scores = grid(v, v["grid"])
        if name == "none":
            for n, cut, good, _ in d.outcomes(ref, ref["timed"], groups):
                if cut == "intact" and n in SILENCE and good != scores[0, n]:
                    raise ValueError("unmatched natural onset")
        results[seed, arm] = scores
    print(
        "arm extra_onset_ticks start[0,1,2,4,8]/delay0 start0/delays0-8 starts0-2/delay0 both0-2 both0-2x0-8 all"
    )
    for arm, (_, name) in ARMS.items():
        queries = [((k,), (0,)) for k in ONSET] + [
            ((0,), SILENCE),
            (range(3), (0,)),
            (range(3), range(3)),
            (range(3), SILENCE),
            (ONSET, SILENCE),
        ]
        print(
            arm,
            onset_budget(name),
            *(
                sum(len(intersection(results[s, arm], starts, spans)) for s in t.SEEDS)
                for starts, spans in queries
            ),
        )
    cost = [v["grid"]["costs"] for v in source["runs"]]
    print("grid cpu,KiB", sum(x["cpu_s"] for x in cost), max(x["peak_rss_kib"] for x in cost))
    w.costs(source["runs"])
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=3)
    v = cli.parse_args()
    if v.train:
        if not v.binary or v.archive.exists():
            cli.error("specify --binary and a new archive")
        r.write(v.archive, train(v.train, v.binary, v.jobs))
    describe(r.read(v.archive), r.read(v.archive.with_name("delay-parameters.json.gz")))
