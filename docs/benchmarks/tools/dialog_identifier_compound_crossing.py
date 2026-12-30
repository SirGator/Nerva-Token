"""Measure whether a neural graph can use the spelling after balancing lexical cues."""

import argparse
import csv
import json
import re
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import dialog_identifier_compound_crossing_data as t

s, x, r, p = t.s, t.x, t.r, t.p
jobs = x.base.jobs
ENGINES = x.base.engines
EPOCHS = t.PERIODS * t.REPEATS
COST = {"label": 475027, "inline": 432019}
TARGETS = 77019
HASHES = {
    "label-linked": "7de0c0f51c235756679feaabf98794d1beb205fb1e0fe53aa6c0a3adb5849054",
    "label-crossed": "ff8284d03898cd66623f79add6d304af4a44405fa3d8f7a82e1e8ee08df29972",
    "label-inverted": "6c613a1947b8551f71d9df980aafc39d0621798243a556e23d2b188f8187d2aa",
    "inline-linked": "3fc7a2384409179adcc0d3e51ff72f8e3c2ed0ff355b60df68e6cff7e7ad5df8",
    "inline-crossed": "a2a36f9e82ede27c3e3f36129efe5680ed6b0fdec98ea6bb345b57a6f4775a2f",
    "inline-inverted": "8bb81690fe595e2618530b5a0e9425c04e7af3e3b6b9678c3c36531cd64a19ca",
}
PANELS = {
    "label": "49e7361c0bbcedc993e58fe2e5912b3c2cdacc938c927d2a85ae075aa3e3bb89",
    "inline": "708de1c3bce3cc661998d04aadeea17d7e8567a15e900872867bce5ac70607ad",
}


def recipe():
    settings = x.recipe("mix")
    settings[0] = EPOCHS
    return settings


def check_cost(arm, v):
    a = arm.split("-")[0]
    best = 2688 if arm.endswith("-crossed") else 5376
    if v != [[COST[a], TARGETS, t.table_for(arm), best]] * t.PERIODS:
        raise ValueError("unmatched token, target or cue distribution")


def prepare(arm, root, binary):
    text = t.exercises(arm)
    if p.sha(text) != HASHES[arm]:
        raise ValueError("changed practice")
    root.mkdir(exist_ok=False, parents=True)
    (root / "train.tsv").write_text(text, encoding="utf-8")
    (root / "words.txt").write_text(x.lex.selection(), encoding="ascii")
    (root / "stages").write_text(
        x.base.audit.lesson_text(t.lessons(), t.SIZE * t.PERIODS), encoding="ascii"
    )
    v = t.inventory(root, binary, arm, text)
    check_cost(arm, v)
    return v


def panel(layout):
    records = t.panel(layout)
    if len(records) != 3072 or p.fingerprint(records) != PANELS[layout]:
        raise ValueError("changed assessment")
    return records


def train(root, binary, arm):
    counts = prepare(arm, root, binary)
    path = jobs.train(root, recipe(), binary=binary, device=0, checkpoint_every=EPOCHS // 2)
    with path.with_suffix(".tsv").open() as f:
        curve = list(csv.DictReader(f, delimiter="\t"))
    meta = json.loads(path.with_suffix(".meta").read_text())
    output = {"arm": arm, "meta": meta, "curve": curve, "inventory": counts}
    args = SimpleNamespace(binary=binary, label="crossing-" + arm, plain=False, device=0)
    with tempfile.TemporaryDirectory() as td:
        args.checkpoint = Path(td) / "middle.nvt"
        snapshot = root / f"snapshots/epoch-{EPOCHS // 2:06d}.nvs"
        subprocess.run([binary, "freeze", snapshot, args.checkpoint], check=True)
        output["mid"] = ENGINES.direct(args, panel(arm.split("-")[0]))
    args.checkpoint = path
    for layout in t.LAYOUTS:
        output[layout] = ENGINES.direct(args, panel(layout))
    output["shared"] = ENGINES.direct(args, x.base.prompts())
    output["natural"] = ENGINES.direct(args, s.fresh.items())
    return output


def spelling(item, row):
    """Where did a three-part name change? These counts can overlap."""
    expected = re.fullmatch(r"([a-z]+)([1-9_])([a-z]+)", item.name)
    if not expected or expected[1] == expected[3] or expected[2] == str(item.n):
        raise ValueError("ambiguous compound test")
    actual = p.parts(row["text"]) if row["stop"] == "stop" else None
    if not actual:
        return Counter(unparsed=1)
    name, _, number = actual
    got = re.fullmatch(r"([a-z]+)([0-9_])([a-z]+)", name)
    if not got:
        return Counter(other=1)
    if name == item.name:
        return Counter(intact=1)
    return Counter(
        changed=1,
        repeated=got[1] == got[3],
        left_twice=got[1] == got[3] == expected[1],
        right_twice=got[1] == got[3] == expected[3],
        use_operand=got[2] == str(item.n),
        use_separator=str(number) == expected[2],
        only_separator=(got[1] == expected[1] and got[3] == expected[3]),
    )


def metrics(items, records):
    """Match both spellings of a case before aggregating over content or task."""
    if len(items) != 3072 or len(records) != 3072:
        raise ValueError("incomplete test panel")
    totals = Counter()
    for block in range(0, len(items), t.GROUP):
        hits = []
        marked = []
        details = []
        for i in range(16):
            q, y = items[block + i], records[block + i]
            frame, other = (i // 8, i // 4 % 2)
            if q.name.count("_") != 1 - other:
                raise ValueError("missing matched name")
            grade = p.grade(q, y)
            good = bool(grade["correct"])
            wrote = 97 in y["ids"]
            totals["correct", frame, other] += good
            totals["written", frame, other] += wrote
            totals["name", frame, other] += grade["name"]
            hits.append(good)
            details.append(grade)
            for key, value in spelling(q, y).items():
                totals["spelling", key] += value
            marked.append(wrote != bool(other))
        for i in (0, 8):
            for j in range(4):
                both = hits[i + j] and hits[i + 4 + j]
                totals["paired"] += both
                totals["paired_in", i // 8, j // 2] += both
                # Descriptive decomposition after the primary experiment.
                a, b = details[i + j], details[i + 4 + j]
                shared = {k for k in ("parsed", "name", "op", "number") if a[k] and b[k]}
                for k in shared:
                    totals["both", k] += 1
                if "parsed" not in shared:
                    reason = "unparsed"
                elif len(shared) == 4:
                    reason = "ok"
                elif len(shared) < 3:
                    reason = "multiple"
                else:
                    (reason,) = {"name", "op", "number"} - shared
                if (reason == "ok") != both:
                    raise ValueError("inconsistent paired grade")
                totals["reason", reason] += 1
                totals["separator"] += marked[i + j] and marked[i + 4 + j]
            totals["within", i // 8] += all(hits[i : i + 8])
        totals["control"] += all(marked)
        totals["complete"] += all(hits)
    return totals


def audit(data):
    arm, m, curve = data["arm"], data["meta"], data["curve"]
    mode = arm.split("-")[0]
    check_cost(arm, data["inventory"])
    if (
        m["settings"] != list(map(str, recipe()))
        or m["lexicon_sha256"] != x.lex.LEXICON
        or m["device"] != 0
        or m["checkpoint_every"] != EPOCHS // 2
        or m["training_sha256"] != HASHES[arm]
        or int(curve[-1]["targets"]) != EPOCHS * TARGETS
        or int(curve[-1]["transitions"]) != EPOCHS * COST[mode]
    ):
        raise ValueError("training contract changed")
    rows = [tuple(line.split("\t")) for line in t.exercises(arm).splitlines()]
    x.base.audit.inspect_run(m, curve, [], rows, [], "practice", lessons=t.lessons())
    for name in (*t.LAYOUTS, "natural", "shared"):
        s.verify_eval(m, data[name], 1)
    mid = data["mid"]
    s.verify_eval({**m, "sha256": mid["sha256"], "bytes": mid["bytes"]}, mid, 1)
    if mid["sha256"] == m["sha256"]:
        raise ValueError("identical intermediate and final checkpoints")
    output = {layout: metrics(panel(layout), data[layout]["records"]) for layout in t.LAYOUTS}
    output["mid"] = metrics(panel(mode), mid["records"])
    output["shared"] = sum(
        p.grade(q, v)["correct"]
        for q, v in zip(x.base.prompts(), data["shared"]["records"], strict=True)
    )
    output["natural"] = s.fresh.measure(data["natural"]["records"])[0]
    return output


def describe(data):
    out = audit(data)
    arm, meta, last = data["arm"], data["meta"], data["curve"][-1]
    print(
        "training",
        arm,
        *(last[k] for k in ("transitions", "targets", "train_nll", "neurons", "edges")),
        *(meta[k] for k in ("elapsed_s", "cpu_s", "peak_rss_kib", "sampled_peak_mib")),
    )
    for name in ("mid", *t.LAYOUTS):
        v = out[name]
        print(
            arm,
            name,
            *(v[k] for k in ("control", "separator", "paired", "complete")),
            *(
                v[k, j, i]
                for k in ("correct", "written", "name")
                for j in range(2)
                for i in range(2)
            ),
        )
        print("paired_in", arm, name, *(v["paired_in", f, j] for f in range(2) for j in range(2)))
    v = out[arm.split("-")[0]]
    print(
        "spelling",
        arm,
        *(
            v["spelling", key]
            for key in (
                "unparsed",
                "other",
                "intact",
                "changed",
                "repeated",
                "left_twice",
                "right_twice",
                "use_operand",
                "use_separator",
                "only_separator",
            )
        ),
    )
    print("both", arm, *(v["both", k] for k in ("parsed", "name", "op", "number")))
    print(
        "reason",
        arm,
        *(v["reason", k] for k in ("unparsed", "multiple", "name", "op", "number", "ok")),
    )
    print(
        "transfer",
        arm,
        out["shared"],
        *(out["natural"][k] for k in ("strict", "name", "op", "number")),
    )
    tests = [data[name] for name in ("mid", *t.LAYOUTS, "shared", "natural")]
    print(
        "tests",
        arm,
        sum(v["elapsed_s"] for v in tests),
        sum(v["cpu_s"] for v in tests),
        max(v["peak_rss_kib"] for v in tests),
    )
    return out


def evaluate(by, layout):
    links, both, rev = [by[f"{layout}-{k}"] for k in t.POLICIES]
    groups = both[layout]["control"]
    paired = both[layout]["paired"]
    gain = paired - max(links[layout]["paired"], rev[layout]["paired"])
    shared = both["shared"] - max(links["shared"], rev["shared"])
    return (
        groups,
        paired,
        gain,
        shared,
        groups >= 144 and paired >= 256 and gain >= 192 and shared >= -103,
    )


def compare(records):
    if (
        len({v["arm"] for v in records}) != len(records)
        or len({v["meta"]["engine_sha256"] for v in records}) != 1
    ):
        raise ValueError("repeated condition or changed runtime")
    by = {v["arm"]: describe(v) for v in records}
    for layout in t.LAYOUTS:
        if all(f"{layout}-{k}" in by for k in t.POLICIES):
            print("decision", layout, *evaluate(by, layout))
    return by


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path, nargs="+")
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--arm", choices=t.ARMS)
    args = cli.parse_args()
    if args.train:
        if not args.binary or not args.arm or len(args.archive) != 1 or args.archive[0].exists():
            cli.error("specify --binary, --arm and a new archive")
        r.write(args.archive[0], train(args.train, args.binary, args.arm))
    compare([r.read(path) for path in args.archive])
