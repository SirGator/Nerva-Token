"""Test the second letter in ABA against four alternatives and the repeated port A."""

import argparse
from collections import Counter
from itertools import combinations, product
from pathlib import Path
from statistics import median

import dialog_word_serial_middle as diag
import dialog_word_serial_onset as v

paths, w, s, h, b = diag.paths, v.w, v.s, v.h, v.b
BASE = Path(__file__).resolve().parents[1] / "dialog-words" / "serial-onset.json.gz"


def pairs():
    for a in s.ALPHABET:
        for x, y in combinations(s.ALPHABET.replace(a, ""), 2):
            yield a, x, y


def stimuli(arm):
    before, after = v.CLOCKS[v.ARMS[arm][1]]
    gaps = [str(i) for i, used in enumerate((before, before, before, after), 1) if used]
    lines = []
    for a, x, y in pairs():
        # Swap states before the first answer, then give exactly the same
        # first output on both branches. A delayed response lives in the prefix.
        seq = [a + m + a + "?" for m in (x, y)] + [a]
        fields = [t.encode().hex() for t in seq] + ["0"]
        if gaps:
            fields += [",".join(gaps)] * 2
        lines.append("\t".join(fields) + "\n")
    return "".join(lines), 5 + len(gaps)


def pack(lines, ticks):
    buf = bytearray()
    for line, (_, m) in zip(lines, product(pairs(), diag.MASKS), strict=True):
        t, mask, *z = line.split()
        if (int(t), int(mask)) != (ticks, m):
            raise ValueError("wrong physical time or intervention")
        buf.extend(diag.ROW.pack(*map(float, z)))
    return bytes(buf)


def capture(data, root, binary):
    if data["engine"] != w.engines.digest(binary):
        raise ValueError("wrong engine")
    out = []
    for run in data["runs"]:
        folder = root / run["arm"] / str(run["seed"])
        model = folder / "model.nvt"
        if w.engines.digest(model) != run["final"]:
            raise ValueError("wrong graph")
        text, ticks = stimuli(run["arm"])
        trial = paths.replay([binary, "transfer", model], text, lambda it, t=ticks: pack(it, t))
        out.append(dict(arm=run["arm"], seed=run["seed"], sha256=run["final"], **trial))
    return {"engine": data["engine"], "runs": out}


def test_options(a, responses, raw):
    options = set(s.ALPHABET) - {a}
    if set(responses) != options:
        raise ValueError("one trial per middle letter required")
    c = Counter()
    diffs = []
    for x, z in responses.items():
        q = a + x + a
        target = z[w.SYMBOLS.index(x)]
        top = diag.neuron(z)
        rank = 1 + sum(score > target for score in z)
        answer = raw[q + "?"]
        if answer[0] == a and answer[1] != top:
            raise ValueError("different intact decision")
        c["starts"] += answer[0] == a
        c["right"] += answer.startswith(q + ".")
        c["triple"] += answer.startswith(a * 3 + ".")
        c["forced"] += top == x
        c["outer"] += top == a
        c["second"] += top == a and rank == 2 and z.count(target) == 1
        c["above"] += all(diag.margin(z, x, y) > 0 for y in options - {x})
        diffs.append(diag.margin(z, x, a))
    return c, diffs


def assess(run, rec):
    if (run["arm"], run["seed"], run["final"]) != (rec["arm"], rec["seed"], rec["sha256"]):
        raise ValueError("changed graph")
    series = paths.unpack(rec, diag.ROW, stimuli(run["arm"])[0])
    qs = b.questions(h.pool(h.partitions(run["seed"])))
    raw = w.decode(run["observations"][-1], qs)
    counter, margins = Counter(), []
    obs = {a: {} for a in s.ALPHABET}
    for a, x, y in pairs():
        z = [next(series) for _ in diag.MASKS]
        for name, vector in ((x, z[0]), (y, z[-1])):
            if obs[a].setdefault(name, vector) != vector:
                raise ValueError("choice of rival changed identical inputs")
        for m in diag.MASKS:
            p, q = z[m], z[15 - m]
            ranked = diag.margin(p, y, x) > 0 and diag.margin(q, x, y) > 0
            counter[m, "rank"] += ranked
            counter[m, "selected"] += (diag.neuron(p), diag.neuron(q)) == (y, x)
    if next(series, None) is not None:
        raise ValueError("excess trials")
    for a in s.ALPHABET:
        counts, diffs = test_options(a, obs[a], raw)
        counter.update(counts)
        margins.extend(diffs)
    return counter, margins


def report(data, trials):
    v.verify(data)
    if data["engine"] != trials["engine"]:
        raise ValueError("changed execution engine")
    groups = {k: (Counter(), []) for k in v.ARMS}
    for run, rec in zip(data["runs"], trials["runs"], strict=True):
        stats, diffs = assess(run, rec)
        acc, margins = groups[run["arm"]]
        acc.update(stats)
        margins.extend(diffs)
    for k, (c, diffs) in groups.items():
        print(
            k,
            *(c[t] for t in ("starts", "right", "triple", "forced", "outer", "second", "above")),
            round(median(diffs), 3),
        )
        print("rank", *(c[m, "rank"] for m in diag.MASKS))
        print("selected", *(c[m, "selected"] for m in diag.MASKS))
    costs = [r["costs"] for r in trials["runs"]]
    print(
        "seconds, cpu, KiB",
        sum(t["elapsed_s"] for t in costs),
        sum(t["cpu_s"] for t in costs),
        max(t["peak_rss_kib"] for t in costs),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    args = cli.parse_args()
    base = v.r.read(BASE)
    if args.root:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        v.r.write(args.archive, capture(base, args.root, args.binary))
    report(base, v.r.read(args.archive))
