"""Follow the same held-out pairs as skills are acquired and lost between training phases."""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path

import dialog_word_suffix_check as check

m = check.m
FIELDS = ("match", "end", "first", "middle", "last", "all")


def matrix(data):
    out = {}
    if (
        not data["runs"]
        or len(set(data["seeds"])) != len(data["seeds"])
        or len(set(data["arms"])) != len(data["arms"])
    ):
        raise ValueError("empty or duplicated comparisons")
    for (s, k), run in zip(product(data["seeds"], data["arms"]), data["runs"], strict=True):
        if (s, k, run["final"]) != (run["seed"], run["arm"], run["observations"][-1]["sha256"]):
            raise ValueError("condition or checkpoint mismatch")
        if len(run["observations"]) != int(run["settings"][0]):
            raise ValueError("incomplete learning curve")
        names = m.words(s)[1]
        cases = list(check.targets(names))
        qs = m.n.probes(names)
        _, _, wait, code = check.p.settings(run)
        for e, obs in enumerate(run["observations"], 1):
            y = m.t.decode(obs, code, qs, data["engine"], wait)
            a = check.paired(names, cases, y)
            d = m.x.evaluate(names, names, y)
            a.update(joint=d["joint"], missing=d["missing"], bare=d["bare"])
            out[s, k, e] = a
    return out


def describe(data, before=None, details=False):
    by = matrix(data)
    last = max(e for _, _, e in by)
    if before is None:
        before = last - 2
    if not 0 < before < last:
        raise ValueError("invalid reference")
    if details:
        print("arm seed epoch", *FIELDS, "joint missing bare")
        for (s, k, e), a in by.items():
            print(k, s, e, *(len(a[key]) for key in FIELDS), a["joint"], a["missing"], a["bare"])
    print("arm epoch", *FIELDS, "joint missing bare")
    for k in data["arms"]:
        change = Counter()
        for e in range(1, last + 1):
            total = Counter()
            for s in data["seeds"]:
                row = by[s, k, e]
                for f in FIELDS:
                    total[f] += len(row[f])
                    if e == last:
                        ref = by[s, k, before][f]
                        change["lost", f] += len(ref - row[f])
                        change["gained", f] += len(row[f] - ref)
                for f in ("joint", "missing", "bare"):
                    total[f] += row[f]
            print(k, e, *(total[f] for f in (*FIELDS, "joint", "missing", "bare")))
        for direction in ("lost", "gained"):
            print(k, direction, *(change[direction, k1] for k1 in FIELDS))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--before", type=int)
    cli.add_argument("--details", action="store_true")
    args = cli.parse_args()
    describe(m.r.read(args.archive), args.before, args.details)
