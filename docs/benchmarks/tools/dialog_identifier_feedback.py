"""Separate a planned second output from sensitivity to the first token."""

import argparse
import math
import struct
from collections import Counter
from pathlib import Path
from statistics import median
from typing import NamedTuple

import dialog_identifier_distance as d
import dialog_word_order_paths as paths

r, lex, b = d.archive, d.lex, d.base


class Probe(NamedTuple):
    label: str
    ticks: int
    source: str = "lexicon"
    wait: int = 0
    output: int = 0

    @property
    def second(self):
        return self.ticks + self.output


CASES = {
    "full": Probe("t2-pair-16464", 2),
    "terminal": Probe("distance-terminal-16464", 2, "distance"),
    "late": Probe("distance-late-16464", 2, "distance"),
    "three": Probe("pair-16464", 3),
}
TIMED = {
    f"t{t}w{w}o{o}": Probe(f"emit-full-16464-t{t}w{w}o{o}", t, "prefix", w, o)
    for t, w, o in [(2, 0, 1), (2, 0, 2), (1, 2, 2), (1, 2, 0), (1, 1, 2), (2, 1, 1)]
}
PROBES = CASES | TIMED
# t, changed, rms, max, top x, top y, xx, xy, yx, yy
FMT = struct.Struct("<BHddHH4f")
END = 6


def pairs():
    for q in b.task.panel():
        if not {q.name, q.name[::-1]} & lex.SINGLE:
            yield q


def queries(arm):
    for q in pairs():
        yield d.render(q, arm) if arm in d.ARMS else q


def controls(root, arm):
    design = PROBES[arm]
    label, ticks = design.label, design.ticks
    data = r.read(root / f"{label}.json.gz")
    row = data[design.source]
    m = row["metadata"]
    if m["sha256"] != data["sha256"] or row["ports"] != lex.PORTS or int(m["settings"][5]) != ticks:
        raise ValueError("unmatched ports or checkpoint")
    if design.source == "prefix":
        import dialog_identifier_prefix as pref

        if (
            row["arm"] != "full"
            or row["wait"] != design.wait
            or row.get("output_wait", 0) != design.output
        ):
            raise ValueError("wrong response timing")
        pref.verify(data)
    record = row["test"] if arm in d.ARMS else data
    if record["sha256"] != data["sha256"]:
        raise ValueError("changed reference")
    by_key = {q["key"]: q for q in record["records"]}
    rows = [by_key[q.key] for q in queries(arm)]
    if len(rows) != 448 or any(
        q.prompt != a["prompt"] for q, a in zip(queries(arm), rows, strict=True)
    ):
        raise ValueError("missing question")
    return data["sha256"], rows


def ports(q):
    i, j = q.name
    return ord(i) + 2, ord(j) + 2


def requests(arm):
    design = PROBES[arm]
    return "".join(
        f"{q.prompt.encode().hex()}\t{i}\t{j}\t{design.wait}\t{END - design.ticks}\n"
        for q in queries(arm)
        for i, j in [ports(q)]
    )


def pack(lines):
    out = []
    for line in lines:
        t, n, rms, high, u, v, *values = line.split()
        out.append(
            FMT.pack(int(t), int(n), float(rms), float(high), int(u), int(v), *map(float, values))
        )
    return b"".join(out)


def measure(root, files, binary, arm):
    sha, _ = controls(files, arm)
    (model,) = (root / PROBES[arm].label).glob("*.nvt")
    if paths.w.engines.digest(model) != sha:
        raise ValueError("wrong frozen graph")
    return dict(
        arm=arm, sha256=sha, **paths.replay([binary, "feedback-dialog", model], requests(arm), pack)
    )


def analyze(arm, source, rows):
    ticks = PROBES[arm].second
    stats = Counter()
    gaps = [[] for _ in range(END + 1)]
    for q, ref in zip(queries(arm), source, strict=True):
        i, j = ports(q)
        for t in range(END + 1):
            k, n, rms, high, u, v, aa, ab, ba, bb = next(rows)
            same = n == 0
            if (
                t != k
                or n > 514
                or max(u, v) >= 514
                or not all(map(math.isfinite, (aa, ab, ba, bb, rms, high)))
                or not 0 <= rms <= high
                or same != (high == 0)
                or (same and (aa, ab, u) != (ba, bb, v))
                or (t == 0 and not same)
                or max(abs(aa - ba), abs(ab - bb)) > high
            ):
                raise ValueError("invalid branch observation")
            stats[t, "any"] += not same
            stats[t, "winner"] += u != v
            stats[t, "pair"] += (aa, ab) != (ba, bb)
            interaction = (aa - ab) - (ba - bb)
            stats[t, "self"] += interaction > 0
            stats[t, "other"] += interaction < 0
            gaps[t].append(high)
            if t == 0:
                first = u
                stats["first"] += int(u == i)
                stats["same-first"] += int(u == ref["ids"][0])
            if t == ticks:
                stats["forced"] += int(u == j)
                stats["prefix"] += int(first == i and u == j)
                if first in (i, j) and len(ref["ids"]) > 1:
                    stats["checked"] += 1
                    stats["same-second"] += int((u if first == i else v) == ref["ids"][1])
    if next(rows, None) is not None:
        raise ValueError("extra probe")
    return stats, gaps


def contrast(left, right):
    """Both rows are stored in their own correct-first, reversed order."""
    aa, ab = left[6] - left[7], left[8] - left[9]
    ba, bb = right[9] - right[8], right[7] - right[6]
    context = (ba + bb - aa - ab) / 4
    repeat = (aa - ab + ba - bb) / 4
    bias = (aa + bb) / 2
    return context, repeat, bias


def margins(run, arm):
    rows = list(paths.unpack(run, FMT, requests(arm)))
    qs = list(queries(arm))
    stride = END + 1
    if len(rows) != stride * len(qs):
        raise ValueError("incomplete trial")
    print(
        "arm tick positive-context positive-return over-return over-bias both-second both-prefix med-context med-return med-bias"
    )
    first = Counter()
    first_terms = []
    for t in range(1, END + 1):
        above = Counter()
        controls = []
        for k in range(0, len(qs), 2):
            q, other = qs[k : k + 2]
            if (q.name, q.op, q.n) != (other.name[::-1], other.op, other.n):
                raise ValueError("mismatched reversals")
            i, j = ports(q)
            a, b = k * stride, (k + 1) * stride
            x, y = rows[a + t], rows[b + t]
            c, rp, d = contrast(x, y)
            if t == PROBES[arm].second:
                context, _, common = contrast(rows[a], rows[b])
                correct = -context
                first["positive"] += correct > 0
                first["beats_bias"] += correct > abs(common)
                first["wins"] += rows[a][4] == i and rows[b][4] == j
                first["both_positive"] += correct > 0 and c > rp
                first["recent"] += correct < 0 and c > rp
                first["same_sign"] += common * d > 0
                first_terms.append((correct, abs(common)))
            both = x[4] == j and y[4] == i
            controls.append((c, rp, abs(d)))
            above["context"] += c > 0
            above["return"] += rp > 0
            above["excess"] += c > rp
            above["inner"] += c > rp + abs(d)
            above["both"] += both
            above["prefix"] += both and rows[a][4] == i and rows[b][4] == j
            if (c > rp + abs(d)) != (x[6] < x[7] and y[6] < y[7]):
                raise ValueError("margin identity failed")
        print(
            arm,
            "gaps",
            t,
            *(above[key] for key in ("context", "return", "excess", "inner", "both", "prefix")),
            *(f"{median(x):.7g}" for x in zip(*controls, strict=True)),
        )

    print(
        arm,
        "first-letter",
        dict(first),
        *(f"{median(x):.7g}" for x in zip(*first_terms, strict=True)),
    )


def describe(files, data, design=CASES):
    if len(data["engine"]) != 64 or list(design) != [q["arm"] for q in data["runs"]]:
        raise ValueError("unmatched design")
    print("arm elapsed any winner candidate positive negative med_max max")
    for run in data["runs"]:
        arm = run["arm"]
        sha, refs = controls(files, arm)
        if sha != run["sha256"]:
            raise ValueError("mismatched source")
        counts, gaps = analyze(arm, refs, paths.unpack(run, FMT, requests(arm)))
        for t in range(END + 1):
            print(
                arm,
                t,
                *(counts[t, k] for k in ("any", "winner", "pair", "self", "other")),
                f"{median(gaps[t]):.7g}",
                f"{max(gaps[t]):.7g}",
            )
        print(
            arm,
            "first forced prefix matched_first checked matched_second",
            *(
                counts[k]
                for k in ("first", "forced", "prefix", "same-first", "checked", "same-second")
            ),
        )
        print(arm, run["costs"])
        margins(run, arm)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--timed", action="store_true")
    a = cli.parse_args()
    design = TIMED if a.timed else CASES
    files = a.archive.parent
    if a.root:
        if not a.binary or a.archive.exists():
            cli.error("specify --binary and a new archive")
        result = [measure(a.root, files, a.binary, k) for k in design]
        r.write(a.archive, {"engine": paths.w.engines.digest(a.binary), "runs": result})
    describe(files, r.read(a.archive), design)
