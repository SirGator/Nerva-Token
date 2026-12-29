"""Acutely exchange only the learned offsets on the six lowercase syllable ports."""

import argparse
from collections import Counter
from itertools import chain
from pathlib import Path

import dialog_word_pulses as pulse
import dialog_word_receptors as rec
import dialog_word_suffix_check as check

p, w, r = pulse.p, pulse.w, pulse.r


def controls(root):
    for study, arms in (
        ("kinetics", ("short", "default", "long")),
        ("suffix", ("finish", "shuffle")),
    ):
        data = r.read(root / f"{study}.json.gz")
        for arm in arms:
            runs = [q for q in data["runs"] if q["arm"] == arm]
            if [x["seed"] for x in runs] != list(p.m.z.SEEDS):
                raise ValueError("unmatched starts")
            for run in runs:
                yield study, run, data["engine"]


def measure(sources, root, binary):
    out = []
    for study, run, _ in controls(sources):
        s, _t, wait, code, _, ports = pulse.pulses(run)
        qs = list(chain.from_iterable(check.targets(p.m.words(s)[1])))
        f = root / study / run["arm"] / str(s) / "model.nvt"
        if w.engines.digest(f) != run["final"]:
            raise ValueError("changed control checkpoint")
        for mode in rec.CHOICES:
            a = p.t.predict(binary, f, qs, code, wait, probe_input=(mode, ports))
            out.append({"arm": run["arm"], "seed": s, "mode": mode, "data": a})
    return {"engine": w.engines.digest(binary), "runs": out}


def describe(sources, d):
    totals = Counter()
    records = iter(d["runs"])
    keys = []
    for _, run, engine in controls(sources):
        s, _t, wait, code, _, ports = pulse.pulses(run)
        arm = run["arm"]
        names = p.m.words(s)[1]
        cases = list(check.targets(names))
        qs = list(chain.from_iterable(cases))
        original = p.t.decode(run["observations"][-1], code, p.m.n.probes(names), engine, wait)
        for mode in ("trained", *rec.CHOICES):
            if mode == "trained":
                y = original
            else:
                q = next(records)
                a = q["data"]
                if (q["seed"], q["arm"], q["mode"], a["sha256"]) != (
                    s,
                    arm,
                    mode,
                    run["final"],
                ) or min(a[k] for k in ("elapsed_s", "cpu_s", "peak_rss_kib")) <= 0:
                    raise ValueError("misaligned intervention")
                y = p.t.decode(a, code, qs, d["engine"], wait, probe_input=(mode, ports))
            sets = check.paired(names, cases, y)
            for k, ids in sets.items():
                totals[arm, mode, k] += len(ids)
            totals[arm, mode, "changed"] += sum(original[q.prompt] != y[q.prompt] for q in qs)
            if (arm, mode) not in keys:
                keys.append((arm, mode))
    if next(records, None) is not None:
        raise ValueError("surplus measurements")
    fields = ("match", "end", "first", "middle", "last", "all", "changed")
    print("arm choice", *fields)
    for k, i in keys:
        print(k, i, *(totals[k, i, f] for f in fields))
    costs = [obs["data"] for obs in d["runs"]]
    print("cpu,KiB", sum(a["cpu_s"] for a in costs), max(a["peak_rss_kib"] for a in costs))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("sources", type=Path)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    args = cli.parse_args()
    if args.root:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(args.archive, measure(args.sources, args.root, args.binary))
    describe(args.sources, r.read(args.archive))
