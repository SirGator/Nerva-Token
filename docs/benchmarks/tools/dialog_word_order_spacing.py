"""Compare isolated two-receptor order margins with actual first answers on paced definitions."""

import argparse
import csv
import math
import struct
from collections import defaultdict
from pathlib import Path
from statistics import median

import dialog_word_pulses as pulse
import dialog_word_rhythm as rhythm

p, r = pulse.p, pulse.r
# Six port IDs and their f32 responses. The observation follows three slots.
FMT = struct.Struct("<Bfff")
GAPS = tuple("definition-" + name for name in rhythm.SLOTS)


def margin(x, y):
    """Minimum cross-order L-infinity distance, NERVA.Dynamics.OrderSpacing.apart_iff."""
    a, b, c = x
    d, e, f = y
    return min(abs(a - c), abs(d - f), max(abs(a - b), abs(d - e)), max(abs(b - c), abs(e - f)))


def collect(run, root, binary):
    seed, t, wait, code, _, relevant = pulse.pulses(run)
    path = root / run["arm"] / str(seed) / "model.nvt"
    if (t, wait) != (1, 2) or p.w.engines.digest(path) != run["final"]:
        raise ValueError("unexpected time scale or changed model")

    def pack(f):
        rows = list(csv.DictReader(f, delimiter="\t"))
        if [int(v["port"]) for v in rows] != list(range(len(code.vocab))):
            raise ValueError("reordered input ports")
        records = []
        for i in relevant:
            row = rows[i]
            if tuple(float(row[k]) for k in ("incoming", "ticks", "quiet", "drive")) != (
                0,
                1,
                3,
                0.9,
            ):
                raise ValueError("cannot identify isolated response with live prefix")
            records.append(FMT.pack(i, *(float(row[k]) for k in ("early", "middle", "late"))))
        return b"".join(records)

    return dict(
        seed=seed,
        arm=run["arm"],
        sha256=run["final"],
        **p.replay([binary, "input-pulse", path, "3", "--three"], "", pack),
    )


def entries(run, obs, table, engine):
    seed, _, _, code, _, relevant = pulse.pulses(run)
    if (obs["seed"], obs["arm"], obs["sha256"]) != (seed, run["arm"], run["final"]):
        raise ValueError("wrong checkpoint")
    values = {}
    for i, (port, *v) in zip(relevant, p.unpack(obs, FMT, ""), strict=True):
        if i != port or not all(map(math.isfinite, v)):
            raise ValueError("invalid responses")
        values[i] = v
    rows = rhythm.grid(run, table, engine)
    cases = list(rhythm.panel(seed))
    for j in range(0, len(rows), 4):
        _, _, text, at, _ = cases[j]
        a, b = code.encode(text[: at + 6])[-2:]
        if a == b or (a not in values or b not in values):
            raise ValueError("unrecognized suffix")
        # Each cell has been quiet for exactly three periods. Check both
        # definition orders and both questions independent of the labels.
        for k, (_, _, prompt, x, _) in enumerate(cases[j : j + 4]):
            ids = code.encode(prompt[: x + 6])
            if (
                len(ids) != 5
                or {a, b}.intersection(ids[:3])
                or ids[-2:] != ([a, b] if k < 2 else [b, a])
            ):
                raise ValueError("confounded pulse schedule")
        block = rows[j : j + 4]
        yield (
            margin(values[a], values[b]),
            all(u["natural"][1] for u in block),
            tuple(all(u[g][1] for u in block) for g in GAPS),
        )


def describe(data, tables, obs):
    groups = defaultdict(list)
    for run, tab, item in zip(data["runs"], tables["runs"], obs["runs"], strict=True):
        records = list(entries(run, item, tab, data["engine"]))
        groups[run["arm"]].extend(records)
        print(
            run["arm"],
            run["seed"],
            *(f"{fn(x for x, _, _ in records):.8g}" for fn in (min, median, max)),
            sum(y for _, y, _ in records),
            sum(all(z) for _, _, z in records),
        )
    print("arm n min median max collision natural after before inside all_gaps natural_and_gaps")
    for arm, records in groups.items():
        gaps = [x for x, _, _ in records]
        print(
            arm,
            len(gaps),
            min(gaps),
            median(gaps),
            max(gaps),
            gaps.count(0),
            sum(y for _, y, _ in records),
            *(sum(z[i] for _, _, z in records) for i in range(len(GAPS))),
            sum(all(z) for _, _, z in records),
            sum(y and all(z) for _, y, z in records),
        )
    print(
        "cpu_s elapsed_s peak_rss_kib",
        *(
            op(row["costs"][k] for row in obs["runs"])
            for op, k in ((sum, "cpu_s"), (sum, "elapsed_s"), (max, "peak_rss_kib"))
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("rhythm", type=Path)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    args = cli.parse_args()
    source = r.read(args.source)
    if args.root:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(
            args.archive,
            {
                "engine": p.w.engines.digest(args.binary),
                "runs": [collect(run, args.root, args.binary) for run in source["runs"]],
            },
        )
    describe(source, r.read(args.rhythm), r.read(args.archive))
