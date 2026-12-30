"""Check if a good summed logit margin can mask a wrong repeated-letter decision."""

import argparse
import math
from collections import Counter
from itertools import permutations
from pathlib import Path
from statistics import median

import dialog_word_serial_competition as d
import dialog_word_serial_contrast as c

paths, diag, w = d.paths, d.diag, d.w
BASE = d.BASE.with_name("serial-contrast.json.gz")


def pairs():
    for a, x in permutations(c.s.ALPHABET, 2):
        prefix = a + a + x + "?"
        for q in (a + x + a + "?", a + x + x + "?"):
            yield prefix, q, a, x


def request():
    return "".join(
        "\t".join(v.encode().hex() for v in (p, q, a)) + "\t0\t1,2,3,4\t1,2,3,4\n"
        for p, q, a, _ in pairs()
    )


def capture(source, root, engine):
    if source["engine"] != w.engines.digest(engine):
        raise ValueError("use the original engine")
    records = []
    for run in source["runs"]:
        for i, obs in enumerate(run["observations"], 1):
            path = root / run["arm"] / str(run["seed"]) / f"{i}.nvt"
            if w.engines.digest(path) != obs["sha256"]:
                raise ValueError("different stage")
            trial = paths.replay(
                [engine, "transfer", path], request(), lambda rows: d.pack(rows, 9)
            )
            records.append(
                dict(arm=run["arm"], seed=run["seed"], stage=i, sha256=obs["sha256"], **trial)
            )
    return {"engine": source["engine"], "records": records}


def score(x, y):
    # Magnitude of the negative derivative of softplus(-z), unit temperature.
    def slope(z):
        return math.exp(-z) / (1 + math.exp(-z)) if z >= 0 else 1 / (1 + math.exp(z))

    v = slope(x + y)
    w = slope(2 * y)
    return (
        Counter(
            n=1,
            left=x > 0,
            right=y > 0,
            both=min(x, y) > 0,
            shift=x + y > 0,
            hidden=y <= 0 and x + y > 0,
            small=y <= 0 and v <= 0.01,
        ),
        v,
        w,
    )


def diagnose(run, stage, record):
    obs = run["observations"][stage - 1]
    if (run["arm"], run["seed"], stage, obs["sha256"]) != (
        record["arm"],
        record["seed"],
        record["stage"],
        record["sha256"],
    ):
        raise ValueError("wrong checkpoint")
    stream = paths.unpack(record, diag.ROW, request())
    raw = w.decode(obs, c.b.questions(c.h.pool(c.h.partitions(run["seed"]))))
    saved = {}
    for j, (p, q, a, z) in enumerate(pairs()):
        results = [next(stream) for _ in diag.MASKS]
        left, right = results[0], results[15]
        if saved.setdefault(p, left) != left:
            raise ValueError("a different foil changed the same question")
        for t, vec in ((p, left), (q, right)):
            top = diag.neuron(vec)
            if raw[t].startswith(a) and raw[t][1] != top:
                raise ValueError("free choice differs from probe")
        x = diag.margin(left, a, z)
        y = diag.margin(right, z, a)
        count, v, u = score(x, y)
        count["lost_right"] = diag.neuron(right) == a
        count["free_both"] = raw[p].startswith(a) and raw[q].startswith(a)
        yield ("outer", "back")[j % 2], count, (x, y, x + y), None if y > 0 else (v, u)
    if next(stream, None) is not None:
        raise ValueError("extra probe")


def report(source, trial):
    if source["engine"] != trial["engine"]:
        raise ValueError("different runtime")
    c.verify(source)
    agg = {}
    jobs = [(run, i) for run in source["runs"] for i in range(1, c.v.EPOCHS + 1)]
    for (run, i), rec in zip(jobs, trial["records"], strict=True):
        for kind, count, gaps, slopes in diagnose(run, i, rec):
            total, h, derivatives = agg.setdefault((run["arm"], kind, i), (Counter(), [], []))
            total.update(count)
            h.append(gaps)
            if slopes is not None:
                derivatives.append(slopes)
    for k, (n, margins, derivatives) in agg.items():
        stats = [
            round(median(z), 4)
            for values in (margins, derivatives)
            for z in zip(*values, strict=True)
        ]
        print(
            *k,
            *(
                n[z]
                for z in (
                    "n",
                    "free_both",
                    "left",
                    "right",
                    "both",
                    "shift",
                    "hidden",
                    "small",
                    "lost_right",
                )
            ),
            *stats,
        )
    costs = [x["costs"] for x in trial["records"]]
    print(
        "seconds cpu peak",
        *(sum(q[k] for q in costs) for k in ("elapsed_s", "cpu_s")),
        max(q["peak_rss_kib"] for q in costs),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    args = cli.parse_args()
    base = c.r.read(BASE)
    if args.root:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        c.r.write(args.archive, capture(base, args.root, args.binary))
    report(base, c.r.read(args.archive))
