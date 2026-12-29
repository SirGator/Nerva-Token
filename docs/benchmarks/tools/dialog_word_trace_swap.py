"""Change only synaptic write strength on the same held-out queries of a frozen graph."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, product
from pathlib import Path

import dialog_roles as r
import dialog_word_binding as b
import dialog_word_extended as x
import dialog_word_names as n
import dialog_word_reversal as rev
import dialog_word_steps as w

SAVED = {"A": 0.65, "F": 0.0}
SCALES = (0.0, 0.325, 0.65, 1.0)
STEPS = (6, 8)


def index(source):
    return {(run["arm"], run["seed"]): run for run in source["runs"] if run["arm"] in SAVED}


def one(root, binary, src, arm, seed, step, scale):
    path = root / arm / str(seed) / f"{step}.nvt"
    expected = src[arm, seed]["observations"][step - 1]
    if w.engines.digest(path) != expected["sha256"]:
        raise ValueError("wrong checkpoint")
    qs = b.questions(n.panels(seed, "normal"))
    obs = w.predict(binary, path, qs, wait=2, probe_write_scale=scale)
    if SAVED[arm] == scale and obs["outputs"] != expected["outputs"]:
        raise ValueError("could not replay original responses")
    return {"arm": arm, "seed": seed, "step": step, "scale": scale, "obs": obs}


def capture(root, binary, source, jobs):
    src = index(source)
    with ThreadPoolExecutor(jobs) as pool:
        futures = [
            pool.submit(one, root, binary, src, *p) for p in product(SAVED, x.SEEDS, STEPS, SCALES)
        ]
        return {
            "version": 1,
            "engine": w.engines.digest(binary),
            "runs": [f.result() for f in futures],
        }


def verify(data, source):
    src = index(source)
    take = {}
    for (arm, seed, t, scale), rec in zip(
        product(SAVED, x.SEEDS, STEPS, SCALES), data["runs"], strict=True
    ):
        assert (rec["arm"], rec["seed"], rec["step"], rec["scale"]) == (arm, seed, t, scale)
        original = src[arm, seed]
        assert original["settings"] == x.settings(seed, arm)
        control = original["observations"][t - 1]
        obs = rec["obs"]
        assert obs["engine_sha256"] == data["engine"] and obs["sha256"] == control["sha256"]
        assert obs["options"] == ["raw", "--probe-write-scale", str(scale), "--response-wait", "2"]
        if SAVED[arm] == scale:
            assert obs["outputs"] == control["outputs"]
        g = n.panels(seed, "normal")
        qs = b.questions(g)
        ref, y = (w.decode(d, qs) for d in (control, obs))
        held = g["novel"]
        flips = Counter()
        for q in chain.from_iterable(held):
            if ref[q.prompt] != y[q.prompt]:
                flips.update(
                    changed=1, lost=ref[q.prompt] == q.answer, gained=y[q.prompt] == q.answer
                )
        out = b.diagnostics(held, y)
        out.update(flips)
        out["reverse"] = w.score(rev.strata(g, seed, "novel")["reverse"], y)["complete"]
        out["train"] = w.score(g["train"], y)["complete"]
        take.setdefault((arm, t, scale), []).append(out)
    return take


def describe(data, source):
    take = verify(data, source)
    print(
        "train-arm epoch probe train exact complete reversed changed lost gained better tied worse"
    )
    for (a, e, s), vals in take.items():
        total = sum(vals, Counter())
        delta = [
            f["complete"] - r["complete"] for f, r in zip(vals, take[a, e, SAVED[a]], strict=True)
        ]
        print(
            a,
            e,
            s,
            *(
                total[k]
                for k in ("train", "exact", "complete", "reverse", "changed", "lost", "gained")
            ),
            sum(x > 0 for x in delta),
            delta.count(0),
            sum(x < 0 for x in delta),
        )
    print(
        "cpu,KiB",
        round(sum(r["obs"]["cpu_s"] for r in data["runs"]), 3),
        max(r["obs"]["peak_rss_kib"] for r in data["runs"]),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=4)
    args = cli.parse_args()
    src = r.read(args.source)
    if args.root:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        d = capture(args.root, args.binary, src, args.jobs)
        r.write(args.archive, d)
    describe(r.read(args.archive), src)
