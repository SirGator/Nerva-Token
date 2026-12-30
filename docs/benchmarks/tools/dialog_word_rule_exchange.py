"""Causal role tests between a target instruction and four practiced alternatives."""

import argparse
import struct
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import dialog_word_rule_patterns as p

l, r, w, paths = p.l, p.l.r, p.l.w, p.paths
GROUPS = ("input", "internal", "output", "rest")
TIMES = (10, 18, 26, 27)
REPLY = struct.Struct("<2B")
OPTIONS = ["--generate", "2"]


def alternatives(v, k):
    """Hold either the verb or the position fixed under a matched or opposite role."""
    if (k - v) % 4 < 2:
        raise ValueError("the target must be outside the common grid")
    for axis, same in product(("rank", "verb"), (True, False)):
        diff = (k - v) % 2 ^ int(not same)
        a, b = (v, (v + diff) % 4) if axis == "rank" else ((k - diff) % 4, k)
        yield axis, same, a, b


def cases(seed):
    for label, pair, kind, v, k, q in l.contexts(seed):
        if label != "novel" or kind != "test":
            continue
        for axis, same, a, b in alternatives(v, k):
            control = l.item(pair, a, b)
            if l.group(seed, a, b) != "common" or same != (control.answer == q.answer):
                raise ValueError("invalid control pair")
            yield axis, same, pair, q, control


def cut(q, t):
    if t == 10:
        return q.prompt.split(" Wort. ")[0]
    if t == 18:
        return q.prompt.split(" Wort. ")[0] + " Wort. "
    if t in (26, 27):
        return q.prompt
    raise ValueError(t)


def payload(seed):
    for _, _, _, q, other in cases(seed):
        for t in TIMES:
            a = cut(q, t)
            b = cut(other, t)
            tail = q.prompt[len(a) :]
            if b + tail != other.prompt:
                raise ValueError("suffix changed")
            entry = "\t".join(text.encode().hex() for text in (a, b, tail))
            yield entry + ("\t0\t13:1\t13:1\n" if t == 27 else "\t1\n")


def codebook(v):
    return l.vocabulary(l.batches(v["seed"], l.ARMS[v["arm"]][1], 16))[0]


def pack(lines, n, code):
    data = bytearray()
    for (_, mask), line in zip(product(range(n), range(16)), lines, strict=True):
        clock, flag, reason, prefix, length, text, tokens = line.rstrip("\n").split("\t")
        ids = list(map(int, tokens.split(",")))
        if (clock, int(flag), reason, prefix, length) != (
            "27",
            mask,
            "length",
            "13",
            "2",
        ) or code.decode(ids).encode().hex() != text:
            raise ValueError("mismatched transfer output")
        data.extend(REPLY.pack(*ids))
    return bytes(data)


def measure(v, root, binary):
    seed, name = v["seed"], v["arm"]
    path = root / name / str(seed) / "model.nvt"
    if w.engines.digest(path) != v["final"]:
        raise ValueError("wrong checkpoint")
    code = codebook(v)
    queries = list(payload(seed))
    raw = paths.replay(
        [binary, "transfer", path, *OPTIONS],
        "".join(queries),
        lambda lines: pack(lines, len(queries), code),
    )
    return {"arm": name, "seed": seed, "sha256": v["final"], "answers": raw}


def study(source, root, binary, jobs):
    with ThreadPoolExecutor(jobs) as pool:
        return {
            "source_engine": source["engine"],
            "engine": w.engines.digest(binary),
            "options": OPTIONS,
            "runs": list(pool.map(lambda v: measure(v, root, binary), source["runs"])),
        }


def follows(y):
    """Exact identity of both generated tokens under all 16 state combinations."""
    if len(y) != 16:
        raise ValueError("incomplete set of transfers")
    if y[0] == y[15]:
        return "stable" if len(set(y)) == 1 else "disrupted"
    for j, key in enumerate(GROUPS):
        if all(value == y[15 if i & (1 << j) else 0] for i, value in enumerate(y)):
            return key
    return "mixed"


def check(v, a):
    seed = v["seed"]
    if (v["arm"], seed, v["final"]) != (a["arm"], a["seed"], a["sha256"]):
        raise ValueError("wrong graph")
    code = codebook(v)
    original = {
        q.prompt: tuple(ids)
        for q, ids in zip(l.panel(seed), v["observations"][-1]["ids"], strict=True)
    }
    raw = paths.unpack(a["answers"], REPLY, "".join(payload(seed)))
    keys = product(cases(seed), TIMES, range(16))
    for ((axis, same, pair, q, ctrl), t, mask), ids in zip(keys, raw, strict=True):
        if mask == 0:
            row = []
        if max(ids) >= len(code.vocab):
            raise ValueError("bad output port")
        row.append(ids)
        if mask == 15:
            if row[0] != original[q.prompt] or row[15] != original[ctrl.prompt]:
                raise ValueError("counterfactual does not reproduce free endpoints")
            truth = tuple(code.encode(q.answer))
            other = tuple(code.encode(ctrl.answer))
            yield t, axis, same, pair, q, ctrl, truth, other, tuple(row)


def sufficient(y, group):
    """Both uniform settings of this group must survive every setting of its complement."""
    if len(y) != 16 or not 1 <= group <= 15:
        raise ValueError("need a nonempty coalition and all state combinations")
    return y[0] != y[15] and all(
        reply == y[15 if i & group else 0] for i, reply in enumerate(y) if i & group in (0, group)
    )


def irreducible(y, group):
    # Sufficiency is monotone, so deleting one member at a time suffices.
    return sufficient(y, group) and all(
        not sufficient(y, group ^ bit) for bit in (1, 2, 4, 8) if bit & group and group != bit
    )


def tally(same, truth, other, y):
    right = y[0] == truth
    donor = y[15] == other
    c = Counter(total=1, correct=int(right), control=int(donor))
    c["distinct"] += y[0] != y[15]
    c["all", follows(y)] += 1
    if donor and (not right if same else right):
        c["eligible"] += 1
        c["select", follows(y)] += 1
        for group in (3, 5, 6, 9, 10, 12):
            c["covers", group] += sufficient(y, group)
            c["minimal", group] += irreducible(y, group)
        for i in range(16):
            c["alone", i] += y[i] == y[15]
            c["both", i] += y[i] == y[15] and y[15 - i] == y[0]
    if same and right and donor:
        c["equal"] += 1
        c["unchanged"] += follows(y) == "stable"
    return c


def verify(source, audit):
    if (
        source["engine"] != audit["source_engine"]
        or audit["options"] != OPTIONS
        or len(audit["engine"]) != 64
    ):
        raise ValueError("wrong lineage or free response settings")
    l.verify(source)
    values = {}
    for v, a in zip(source["runs"], audit["runs"], strict=True):
        for t, axis, same, _, _, _, truth, other, y in check(v, a):
            values.setdefault((v["seed"], v["arm"], t, axis, same), Counter()).update(
                tally(same, truth, other, y)
            )
    return values


def describe(source, audit):
    values = verify(source, audit)
    print(
        "arm time role | total correct control distinct | eligible input internal output rest mixed | internal-alone internal-both | equal unchanged | alone 1 3 | sufficient 3 5 6 9 10 12 | minimal 3 6"
    )
    for arm, t, same in product(l.ARMS, TIMES, (True, False)):
        c = sum(
            (values[seed, arm, t, axis, same] for seed, axis in product(l.SEEDS, ("verb", "rank"))),
            Counter(),
        )
        print(
            arm,
            t,
            "same" if same else "opposite",
            *(c[i] for i in ("total", "correct", "control", "distinct", "eligible")),
            *(c["select", k] for k in (*GROUPS, "mixed")),
            c["alone", 2],
            c["both", 2],
            c["equal"],
            c["unchanged"],
            c["alone", 1],
            c["alone", 3],
            *(c["covers", group] for group in (3, 5, 6, 9, 10, 12)),
            c["minimal", 3],
            c["minimal", 6],
        )
    costs = [a["answers"]["costs"] for a in audit["runs"]]
    print(
        "elapsed_s cpu_s peak_rss_kib",
        sum(c["elapsed_s"] for c in costs),
        sum(c["cpu_s"] for c in costs),
        max(c["peak_rss_kib"] for c in costs),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--source", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=2)
    args = cli.parse_args()
    base = r.read(args.source or args.archive.with_name("rule-combinations.json.gz"))
    if args.root:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(args.archive, study(base, args.root, args.binary, args.jobs))
    describe(base, r.read(args.archive))
