"""Separate changes before and after a pulse at the same unconnected receptors."""

import argparse
import csv
import math
import struct
from collections import Counter
from pathlib import Path
from statistics import median

import dialog_word_onset as o
import dialog_word_pulses as pulse

p, r = pulse.p, pulse.r
# For each delay n we need the old/fresh contrast at 3+n and the
# pulse from the very same initial condition, with no trailing tick.
GAPS = (0, *o.DELAYS)
QUIET = sorted({n + j for n in GAPS for j in (2, 3)})
FMT = struct.Struct("<Bff")


def probe(run, root, binary):
    seed, t, wait, code, _, relevant = pulse.pulses(run)
    f = root / run["arm"] / str(seed) / "model.nvt"
    if (t, wait) != (1, 2) or p.w.engines.digest(f) != run["final"]:
        raise ValueError("unmatched clock or source")

    def pack(stream, n):
        rows = list(csv.DictReader(stream, delimiter="\t"))
        if [int(v["port"]) for v in rows] != list(range(len(code.vocab))):
            raise ValueError("unexpected ports")
        parts = []
        for i in relevant:
            row = rows[i]
            if tuple(float(row[k]) for k in ("incoming", "ticks", "quiet", "drive")) != (
                0,
                1,
                n,
                0.9,
            ):
                raise ValueError("receptor is not isolated")
            parts.append(FMT.pack(i, float(row["old"]), float(row["fresh"])))
        return b"".join(parts)

    records = []
    for n in QUIET:
        records.append(
            dict(
                quiet=n,
                **p.replay(
                    [binary, "input-pulse", f, str(n)],
                    "",
                    lambda stream, delay=n: pack(stream, delay),
                ),
            )
        )
    return {"seed": seed, "arm": run["arm"], "sha256": run["final"], "probes": records}


def decompose(initial, old, fresh):
    # initial = P(h), old = Q(P(h)), fresh = P(Q(h)).
    post = old - initial
    pre = initial - fresh
    return pre, post, old - fresh


def values(run, obs):
    if any(run[k] != obs[k] for k in ("seed", "arm")) or run["final"] != obs["sha256"]:
        raise ValueError("unmatched checkpoint")
    ports = pulse.pulses(run)[-1]
    result = {}
    for n, stage in zip(QUIET, obs["probes"], strict=True):
        if stage["quiet"] != n:
            raise ValueError("wrong quiet period")
        for i, (k, a, b) in zip(ports, p.unpack(stage, FMT, ""), strict=True):
            if k != i or not math.isfinite(a + b):
                raise ValueError("wrong input probe")
            result[i, n] = (a, b)
    return {i: [decompose(result[i, n + 2][1], *result[i, n + 3]) for n in GAPS] for i in ports}


def describe(source, data):
    tables = {}
    for run, obs in zip(source["runs"], data["runs"], strict=True):
        cells = values(run, obs)
        stats = tables.setdefault(run["arm"], [])
        stats.extend(cells.values())
        print(
            run["arm"],
            run["seed"],
            *(
                "".join("+" if x[j][2] > 0 else "-" if x[j][2] < 0 else "=" for x in cells.values())
                for j in range(len(GAPS))
            ),
        )
    print(
        "arm gap n positive zero nondecaying pre_dominates flip_from_initial med_abs_pre med_abs_post med_gap"
    )
    for arm, records in tables.items():
        for j, gap in enumerate(GAPS):
            ds = [v[j] for v in records]
            counts = Counter()
            for row, (pre, post, delta) in zip(records, ds, strict=True):
                counts["plus"] += delta > 0
                counts["zero"] += delta == 0
                counts["up"] += post >= 0
                counts["dominant"] += abs(pre) > abs(post)
                counts["flip"] += row[0][2] * delta < 0
            print(
                arm,
                gap,
                len(ds),
                *(counts[k] for k in ("plus", "zero", "up", "dominant", "flip")),
                *(
                    f"{median(abs(row[k]) if k < 2 else row[k] for row in ds):.7g}"
                    for k in range(3)
                ),
            )
    costs = [entry["costs"] for row in data["runs"] for entry in row["probes"]]
    print(
        "calls cpu_s elapsed_s peak_rss_kib",
        len(costs),
        sum(c["cpu_s"] for c in costs),
        sum(c["elapsed_s"] for c in costs),
        max(c["peak_rss_kib"] for c in costs),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    args = cli.parse_args()
    base = r.read(args.source)
    if args.root:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(
            args.archive,
            {
                "engine": p.w.engines.digest(args.binary),
                "runs": [probe(run, args.root, args.binary) for run in base["runs"]],
            },
        )
    describe(base, r.read(args.archive))
