"""Write a Python expression with a new identifier made from two known words."""

import argparse
import csv
import json
import subprocess
import tempfile
from collections import Counter
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import dialog_identifier_endings as e

lex, base, p, d, r = e.lex, e.base, e.p, e.d, e.r
TOKENS = (
    "preis",
    "gesamt",
    "x",
    "seite",
    "n",
    "i",
    "betrag",
    "p",
    "wert",
    "k",
    "laenge",
    "summe",
    "hoehe",
    "zeit",
    "y",
    "rest",
)
FORMATS = ("terminal", "late", "middle", "early")
ARMS = (*FORMATS, "mix", "stream", "fast")
SEED = 16464
B = 8064
VIEWS = ("novel", "known")
HASHES = {
    "terminal": ("966a5a4a8ff6e9e3556d74d8e680469b45671cc0dfb4beb47ce1c594357cb692", 341971, 55515),
    "late": ("a23ccbbaf6653248dd289e0976229af242614b630982462b1a963576cf832d2e", 344659, 55515),
    "middle": ("b21f637e29a1e03156723a5510085cf3a7f43ae8c16c4769ca1cc4850910b1ac", 344659, 55515),
    "early": ("fdff51da3cc54aabb1f826590db0807b50c6370532bf3db106192d0bd07f2dee", 344659, 55515),
}
PANEL = "66efc5cd9183659af814dda0ae22fe567546fc1403f15da636486e693235d24d"
SPLIT = 4030


def pairs(held):
    # Each primitive participates in three novel and three control
    # pairings. Each split tests exactly the same operator/operand list.
    controls, rows = [], []
    for i, j in combinations(range(len(TOKENS)), 2):
        gap = j - i
        if (gap in (1, 8, 15)) == held:
            matched = gap in (2, 14) or (gap == 4 and i // 4 % 2 == 0)
            (controls if matched else rows).append((TOKENS[i], TOKENS[j]))
    return controls + rows


def task(parts, op, n, kind, tag):
    for direction, (a, b) in enumerate((parts, parts[::-1])):
        key = f"{tag}-{op}-{n}-{direction}"
        q = p.Program(key, "", "compound", a + "_" + b, p.OPS[op], n)
        yield d.render(q, kind)


def operands(i, op):
    return [(5 * i + 2 * op + j) % 9 + 1 for j in range(3)]


def assignments(kind):
    for i, parts in enumerate(pairs(False)):
        for j in range(14):
            op = (i + j) % 8
            yield from task(parts, op, operands(i, op)[j // 8], kind, f"practice-{i}")


def test_items(known, kind):
    for i, parts in enumerate(pairs(not known)[:24]):
        for op in range(8):
            n = operands(i, op)[2]
            yield from task(parts, op, n, kind, f"{'known' if known else 'novel'}-{i}")


def cases():
    rows = [q for key in VIEWS for kind in FORMATS for q in test_items(key == "known", kind)]
    if (
        len(rows) != 3072
        or len({q.prompt for q in rows}) != 3072
        or len({q.key for q in rows}) != 3072
    ):
        raise ValueError("ambiguous compound test")
    if p.fingerprint(rows) != PANEL:
        raise ValueError("changed compound test")
    return rows


def samples(kind):
    if kind not in FORMATS:
        raise ValueError(kind)
    # Keep the vocabulary rows at the original file positions. Place both
    # directions in the same half so their punctuation always agrees.
    shared = set(map(int, lex.selection().splitlines()))
    templates = list(base.task.samples("pair"))
    slots = [i for i in range(B) if i not in shared]
    forks = list(assignments(kind))
    if len(slots) != len(forks) or len(slots) != 2688 or sum(i < SPLIT for i in slots) % 2:
        raise ValueError("wrong number of replacement tasks")
    order = sorted(range(len(forks) // 2), key=lambda j: p.sha(f"compound-pair/{j}"))
    for j, k in enumerate(order):
        for bit in (0, 1):
            templates[slots[2 * j + bit]] = forks[2 * k + bit]
    return templates


def block(kind):
    rows = samples(kind)
    targets = [*cases(), *base.prompts()]
    if (
        {q.prompt for q in rows} & {q.prompt for q in targets}
        or {q.answer for q in rows} & {q.answer for q in targets}
        or len({q.prompt: q.answer for q in rows}) != len({(q.prompt, q.answer) for q in rows})
    ):
        raise ValueError("test leakage or conflicting labels")
    output = "".join(f"{q.prompt}\t{q.answer}\n" for q in rows)
    if p.sha(output) != HASHES[kind][0]:
        raise ValueError("changed German practice")
    return output


def forms(arm):
    if arm not in ARMS:
        raise ValueError("unknown plan")
    return (arm,) if arm in FORMATS else ("terminal", "late")


def recipe(arm, *, seed=SEED):
    if arm not in ARMS:
        raise ValueError("unknown plan")
    a = e.recipe(seed)
    if arm == "stream":
        a += ["--turns", 2]
    if arm == "fast":
        a[a.index("--initial-memory") + 1] = 0.3
        i = a.index("--cell-gate") + 1
        a[i : i + 3] = [-4, 8, -0.5]
        a += ["--input-feedback", 4]
    return a


def schedule(arm):
    if len(forms(arm)) == 1:
        return [[(0, B)]] * 18
    # The nearest earlier boundary that does not split a reversed pair.
    h = SPLIT
    return [[(0, h), (B + h, 2 * B)], [(h, B), (B, B + h)]] * 9


def corpus(arm):
    return "".join(block(k) for k in forms(arm))


def budget(arm):
    parts = forms(arm)
    reps = 18 // len(parts)
    t, y = (reps * sum(HASHES[k][i] for k in parts) for i in (1, 2))
    if arm == "stream":
        t += 18 * B // 2
    return t, y


def inventory(root, binary, arm):
    items = sorted({q.name for q in cases()} | {q.name for q in assignments("terminal")})
    ports, ids = lex.coverage.read(
        binary, root / "train.tsv", 256, list(TOKENS) + ["_"] + items, lexicon="words.txt"
    )
    digest = p.sha("".join(f"{i}\t{v.text.hex()}\n" for i, v in enumerate(ports)))
    if digest != lex.PORTS or len(items) != 240 or len(ports) != 514:
        raise ValueError("port or name inventory changed")
    for a in (*TOKENS, "_"):
        if len(ids[a]) != 1 or min(ports[ids[a][0]].prompt, ports[ids[a][0]].answer) < 1:
            raise ValueError("expected an exposed primitive port")
    for item in items:
        a, b = item.split("_")
        if ids[item] != ids[a] + ids["_"] + ids[b]:
            raise ValueError("unexpected whole-name port")
    return (
        sum(v.prompt + v.answer for v in ports) - len(forms(arm)) * B,
        sum(v.answer for v in ports),
    )


def prepare(root, binary, arm):
    root.mkdir(exist_ok=False, parents=True)
    (root / "train.tsv").write_text(corpus(arm), encoding="utf-8")
    (root / "words.txt").write_text(lex.selection(), encoding="ascii")
    (root / "stages").write_text(
        base.audit.lesson_text(schedule(arm), B * len(forms(arm))), encoding="ascii"
    )
    if inventory(root, binary, arm) != tuple(sum(HASHES[k][i] for k in forms(arm)) for i in (1, 2)):
        raise ValueError("changed exposure")


def capture(path, binary, arm, *, seed=SEED):
    with path.with_suffix(".tsv").open() as f:
        curve = list(csv.DictReader(f, delimiter="\t"))
    meta = json.loads(path.with_suffix(".meta").read_text())
    args = SimpleNamespace(
        binary=binary, label="compound-" + arm, seed=seed, plain=False, device=0, response_wait=0
    )
    panel = cases()
    with tempfile.TemporaryDirectory() as td:
        args.checkpoint = Path(td) / "middle.nvt"
        subprocess.run(
            [binary, "freeze", path.parent / "snapshots/epoch-000009.nvs", args.checkpoint],
            check=True,
        )
        mid = base.engines.direct(args, panel)
    args.checkpoint = path
    final = base.engines.direct(args, panel)
    shared = base.engines.direct(args, base.prompts())
    return {"arm": arm, "meta": meta, "curve": curve, "mid": mid, "final": final, "shared": shared}


def train(root, binary, arm, *, seed=SEED):
    prepare(root, binary, arm)
    path = base.jobs.train(
        root, recipe(arm, seed=seed), binary=binary, device=0, checkpoint_every=9
    )
    return capture(path, binary, arm, seed=seed)


def score(items, rows):
    c = Counter()
    correct = []
    for q, y in zip(items, rows, strict=True):
        g = p.grade(q, y)
        c.update(g)
        actual = p.parts(y["text"]) if y["stop"] == "stop" else None
        name = actual[0] if actual else ""
        left, _, right = name.partition("_")
        a, b = q.name.split("_")
        c["left"] += left == a
        c["right"] += right == b
        c["swapped"] += name == b + "_" + a
        c["double"] += bool(right and left == right)
        correct.append(bool(g["correct"]))
    return c, correct


def complete(values):
    if len(values) != 384:
        raise ValueError("incomplete compound panel")
    return (
        sum(values),
        sum(a and b for a, b in zip(values[::2], values[1::2], strict=True)),
        sum(all(values[j : j + 16]) for j in range(0, len(values), 16)),
    )


def grades(items, rows):
    if len(items) != 3072 or len(rows) != len(items):
        raise ValueError("incomplete output")
    by = {}
    for i, group in enumerate(VIEWS):
        right = {}
        for j, kind in enumerate(FORMATS):
            lo = 384 * (4 * i + j)
            sl = slice(lo, lo + 384)
            c, values = score(items[sl], rows[sl])
            by[group, kind] = (
                *complete(values),
                *(
                    c[k]
                    for k in (
                        "name",
                        "op",
                        "number",
                        "parsed",
                        "left",
                        "right",
                        "swapped",
                        "double",
                    )
                ),
            )
            right[kind] = values
        for key, subset in (("together", FORMATS[:2]), ("all", FORMATS)):
            by[group, key] = complete(
                [all(flags) for flags in zip(*(right[k] for k in subset), strict=True)]
            )
    return by


def verify(record, *, seed=SEED):
    arm, m, curve = record["arm"], record["meta"], record["curve"]
    if (
        m["settings"] != list(map(str, recipe(arm, seed=seed)))
        or m["lexicon_sha256"] != lex.LEXICON
        or m["device"] != 0
        or m["checkpoint_every"] != 9
    ):
        raise ValueError("wrong training setup")
    examples = [tuple(v.split("\t")) for v in corpus(arm).splitlines()]
    base.audit.inspect_run(m, curve, [], examples, [], "practice", lessons=schedule(arm))
    last = curve[-1]
    if (int(last["transitions"]), int(last["targets"])) != budget(arm):
        raise ValueError("wrong transition or target count")
    return audit_results(record)


def audit_results(record):
    m = record["meta"]
    for key in ("mid", "final", "shared"):
        e = record[key]
        if (
            e["engine_sha256"] != m["engine_sha256"]
            or e["options"] != ["--device", "0", "batch"]
            or (key != "mid" and e["sha256"] != m["sha256"])
            or min(e[k] for k in ("cpu_s", "elapsed_s", "peak_rss_kib")) <= 0
        ):
            raise ValueError("wrong checkpoint or evaluation command")
    panel = cases()
    common = sum(
        p.grade(q, v)["correct"]
        for q, v in zip(base.prompts(), record["shared"]["records"], strict=True)
    )
    return common, {key: grades(panel, record[key]["records"]) for key in ("mid", "final")}


def describe(record, check=verify):
    common, stages = check(record)
    arm, meta, last = record["arm"], record["meta"], record["curve"][-1]
    print(
        "training",
        arm,
        *(
            last[k]
            for k in (
                "transitions",
                "targets",
                base.jobs.loss_field(meta["settings"]),
                "neurons",
                "edges",
            )
        ),
        *(meta[k] for k in ("elapsed_s", "cpu_s", "peak_rss_kib", "sampled_peak_mib")),
    )
    print(
        "view: correct /384, paired /192, full /24, name op number parsed left right swapped doubled"
    )
    for key, part in stages.items():
        for (split, style), v in part.items():
            print(key, arm, split, style, *v)
    print("shared", arm, common)
    tests = [record[k] for k in ("mid", "final", "shared")]
    print(
        "tests",
        arm,
        sum(v["elapsed_s"] for v in tests),
        sum(v["cpu_s"] for v in tests),
        max(v["peak_rss_kib"] for v in tests),
    )
    return common, stages


def decision(results):
    def pairs(arm):
        return results[arm][1]["final"]["novel", "together"][1]

    n = pairs("mix")
    gain = n - max(pairs("terminal"), pairs("late"))
    common = results["mix"][0] - max(results[k][0] for k in ("terminal", "late"))
    return n, gain, common, n >= 96 and gain >= 20 and common >= -103


def reference_items():
    # One operator per unordered pair, both orientations and both endings.
    panel = cases()
    for i in range(24):
        for style in range(2):
            for direction in range(2):
                yield panel[384 * style + 16 * i + 2 * (i % 8) + direction]


def compare(records):
    if (
        len(records) != len({s["arm"] for s in records})
        or len({s["meta"]["engine_sha256"] for s in records}) != 1
    ):
        raise ValueError("duplicate arm or changed training engine")
    results = {v["arm"]: describe(v) for v in records}
    if {"terminal", "late", "mix"} <= results.keys():
        print("primary", *decision(results))
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path, nargs="+")
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--arm", choices=ARMS)
    v = cli.parse_args()
    if v.train:
        if len(v.archive) != 1 or not v.binary or not v.arm or v.archive[0].exists():
            cli.error("specify one new archive, --binary, --arm and a new --train directory")
        r.write(v.archive[0], train(v.train, v.binary, v.arm))
    compare([r.read(file) for file in v.archive])
