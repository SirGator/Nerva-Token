"""Rehearse difficult and ordinary comparisons after learning a suffix distinction."""

import argparse
from collections import Counter
from itertools import chain
from pathlib import Path

import dialog_word_suffix as tail

m = tail.m
r = m.r
ARMS = ("alternate", "together", "changes", "suffix", "shuffle", "blocked", "throughout")


def order(a, b, arm, seed):
    if arm not in ARMS or len(a) != len(b) or len(a) % 2:
        raise ValueError((arm, len(a), len(b)))
    left, right = a[::2], b[::2]
    first = a + b
    if arm == "alternate":
        return first + list(chain.from_iterable(zip(left, right, strict=True)))
    if arm == "together":
        # Keep whole contrasts (six examples each), two of each kind.
        return first + [
            g[j : j + 12] + h[j : j + 12] for g, h in zip(left, right, strict=True) for j in (0, 12)
        ]
    if arm == "changes":
        return first + right + left
    if arm == "suffix":
        return first + left + right
    if arm == "shuffle":
        return first + m.w.arrange(left + right, seed, "rehearse/tail")
    if arm == "blocked":
        return a + left + b + right
    return list(chain.from_iterable(zip(a + left, b + right, strict=True)))


def prepare(seed, arm):
    source, opts, code, _ = tail.prepare(seed, "finish")
    seq = order(source[: m.HALF], source[m.HALF :], arm, seed)
    assert len(seq) == 3 * m.HALF
    opts[0] = "6"
    opts += ["--phase-ends", str(m.HALF // 2), str(m.HALF)]
    train, _ = m.words(seed)
    forms = {m.h.hint(k, k, i) for k in train for i in m.z.CATEGORY}
    return seq, opts, code, m.t.selection(seq, forms)


def train(root, binary, jobs, arms=ARMS, seeds=m.z.SEEDS):
    return m.train(root, binary, jobs, arms, seeds, design=prepare)


def verify(data):
    rows = m.n.verify_design(data, prepare, m.words, {"together"}, full=True)
    for seed in data["seeds"]:
        ref = None
        for run in data["runs"]:
            if run["seed"] != seed or run["arm"] in ("blocked", "throughout"):
                continue
            prefix = [o["sha256"] for o in run["observations"][:4]]
            if ref is None:
                ref = prefix
            elif prefix != ref:
                raise ValueError("pre-rehearsal states diverged")
    return rows


def compare(data, source):
    known = {q["seed"]: q for q in source["runs"] if q["arm"] == "finish"}
    for run in data["runs"]:
        if run["arm"] in ("blocked", "throughout"):
            continue
        prev = known[run["seed"]]
        for x, y in zip(run["observations"][:4], prev["observations"], strict=True):
            for k in ("sha256", "questions", "ids"):
                if x[k] != y[k]:
                    raise ValueError("first four stages did not reproduce")


def describe(data):
    v = verify(data)
    print("seed arm complete per stage")
    for (s, k), stages in v.items():
        print(s, k, *(t[1]["complete"] for t in stages))
    print("arm epoch n complete same suffix_errors other_errors minimal_errors order_errors")
    for arm in data["arms"]:
        for epoch in range(1, 7):
            t = sum((v[s, arm][epoch - 1][1] for s in data["seeds"]), Counter())
            suf = t["order_last_two_bad"]
            print(
                arm,
                epoch,
                t["n"],
                t["complete"],
                t["matched"],
                suf,
                t["missing_n"] - t["missing"] - suf,
                sum(t[f"near{i}-n"] - t[f"near{i}"] for i in (1, 2, 3)),
                t["order_bad"] - suf,
            )
    m.w.costs(data["runs"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=4)
    cli.add_argument("--prior", type=Path)
    args = cli.parse_args()
    if args.train:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        d = train(args.train, args.binary, args.jobs)
        r.write(args.archive, d)
    study = r.read(args.archive)
    if args.prior:
        compare(study, r.read(args.prior))
    describe(study)
