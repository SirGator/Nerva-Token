"""Reconstruct the effect of exchanging two suffix syllables at unconnected input ports."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

import dialog_word_order_paths as p

w, r = p.w, p.r
VARIANTS = ("", "base_memory_", "base_bias_", "shared_")
KEYS = tuple(pre + k for pre in VARIANTS for k in ("old", "fresh"))


def pulses(run):
    s, t, wait, code = p.settings(run)
    relevant = set()
    pairs = []
    for a, animal, b, k in p.counterfactuals(s):
        if k != "end":
            continue
        ids = code.encode("Ein " + a)
        if (
            ids[:-2] != code.encode("Ein " + a[:2])
            or code.encode("Ein " + b) != ids[:-2] + ids[-2:][::-1]
            or len(set(ids)) != len(ids)
            or len(ids) != 5
        ):
            raise ValueError(
                "need disjoint input cells, matching clocks and exchanged suffix ports"
            )
        pairs.append(tuple(ids[-2:]))
        relevant.update(pairs[-1])
    if len(relevant) != 6 or len(pairs) != 96:
        raise ValueError("changed syllable panel")
    return s, t, wait, code, pairs, sorted(relevant)


def probe(root, binary, data):
    result = []
    for run in data["runs"]:
        s, t, _, code, _, relevant = pulses(run)
        arm = run["arm"]
        for epoch, obs in enumerate(run["observations"], 1):
            file = root / arm / str(s) / f"{epoch}.nvt"
            digest = w.engines.digest(file)
            if obs["sha256"] != digest:
                raise ValueError("changed checkpoint")

            count = len(code.vocab)

            def pack(f, n=count, keep=relevant):
                rows = list(csv.DictReader(f, delimiter="\t"))
                if [int(v["port"]) for v in rows] != list(range(n)) or any(
                    int(v["incoming"]) for v in rows
                ):
                    raise ValueError("expected unconnected receptors")
                return bytes(
                    "\n".join(
                        "\t".join(
                            rows[i][k]
                            for k in (
                                "port",
                                "incoming",
                                "ticks",
                                "quiet",
                                "drive",
                                "memory",
                                "bias",
                                *KEYS,
                            )
                        )
                        for i in keep
                    ),
                    "ascii",
                )

            result.append(
                dict(
                    seed=s,
                    arm=arm,
                    epoch=epoch,
                    sha256=digest,
                    **p.replay([binary, "input-pulse", file, str(3 * t)], "", pack),
                )
            )
    return {"engine": w.engines.digest(binary), "runs": result}


def decode(row, relevant, t):
    v = {}
    if (
        row["inputs"] != w.sha("")
        or min(row["costs"][k] for k in ("elapsed_s", "cpu_s", "peak_rss_kib")) <= 0
    ):
        raise ValueError("invalid cost")
    rows = p.base64.b64decode(row["records"], validate=True).decode("ascii").splitlines()
    for i, r in zip(relevant, rows, strict=True):
        port, incoming, period, quiet, drive, memory, bias, *values = map(float, r.split("\t"))
        if (
            (port, incoming, period, quiet, drive) != (i, 0, t, 3 * t, 0.9)
            or len(values) != 8
            or not all(map(math.isfinite, [memory, bias, *values]))
        ):
            raise ValueError("invalid isolated cell record")
        v[i] = (
            memory,
            bias,
            *(fresh - old for old, fresh in zip(values[::2], values[1::2], strict=True)),
        )
    return v


def inspect(data, records, paths=None):
    if len(records["engine"]) != 64:
        raise ValueError("missing probe engine")
    rows = iter(records["runs"])
    if paths is not None and len(paths["runs"]) != len(data["runs"]):
        raise ValueError("unexpected path count")
    for j, run in enumerate(data["runs"]):
        s, t, wait, code, pairs, ids = pulses(run)
        for e, obs in enumerate(run["observations"], 1):
            q = next(rows)
            if (s, run["arm"], e, obs["sha256"]) != (q["seed"], q["arm"], q["epoch"], q["sha256"]):
                raise ValueError("missing measurement")
            v = decode(q, ids, t)
            distances = [
                [math.hypot(v[a][i], v[b][i]) / math.sqrt(len(code.vocab)) for a, b in pairs]
                for i in range(2, 6)
            ]
            if paths is not None and e == len(run["observations"]):
                path = paths["runs"][j]
                if (path["seed"], path["arm"], path["seen"]["sha256"]) != (
                    s,
                    q["arm"],
                    q["sha256"],
                ):
                    raise ValueError("different path checkpoint")
                test = p.unpack(path["distances"], p.D, p.inputs(s, wait))
                known = [
                    a[0]
                    for (kind, stage, *_), a in zip(p.distances(s, wait), test, strict=True)
                    if (kind, stage) == ("end", "name")
                ]
                if any(
                    not math.isclose(x, y, abs_tol=2e-8, rel_tol=0.0)
                    for x, y in zip(distances[0], known, strict=True)
                ):
                    raise ValueError("isolated pulse no longer reproduces the full network")
            yield (s, q["arm"], e), v, distances
    if next(rows, None) is not None:
        raise ValueError("surplus measurements")


def describe(data, records, paths=None):
    groups = defaultdict(list)
    for (s, k, e), v, d in inspect(data, records, paths):
        groups[k, e].append((v, d))
    print(
        "arm epoch median-memory median-bias fresh<old count RMS-fitted shared-memory shared-bias shared-both"
    )
    for (k, e), rows in groups.items():
        states = [cell for v, _ in rows for cell in v.values()]
        d = [[y for _, ds in rows for y in ds[i]] for i in range(4)]
        print(
            k,
            e,
            *(f"{median(x):.6g}" for x in list(zip(*states, strict=True))[:2]),
            sum(x[2] < 0 for x in states),
            len(states),
            *(f"{median(x):.7g}" for x in d),
        )
    costs = [a["costs"] for a in records["runs"]]
    print("cpu,KiB", sum(a["cpu_s"] for a in costs), max(a["peak_rss_kib"] for a in costs))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--paths", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    args = cli.parse_args()
    source = r.read(args.source)
    if args.root:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(args.archive, probe(args.root, args.binary, source))
    describe(source, r.read(args.archive), r.read(args.paths) if args.paths else None)
