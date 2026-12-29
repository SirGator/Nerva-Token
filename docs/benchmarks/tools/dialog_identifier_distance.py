"""Vary the position of a new identifier using the same two German sentences."""

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path

import dialog_lexicon as lex
import dialog_roles as archive

base = lex.base
p = base.p
OPERATIONS = {
    "+": "Erhöhe den Wert um {}.",
    "-": "Verringere den Wert um {}.",
    "*": "Multipliziere den Wert mit {}.",
    "//": "Teile ganzzahlig durch {}.",
    "%": "Gib den Rest der Division durch {} an.",
    ">": "Ist der Wert größer als {}?",
    "<": "Ist der Wert kleiner als {}?",
    "[]": "Lies das Element mit Index {}.",
}
ARMS = ("late", "early", "middle", "terminal")
HEADER = "Nur den Python-Ausdruck."


def render(row, kind):
    task = OPERATIONS[row.op].format(row.n)
    name = "Die Variable heißt " + row.name + "."
    phrases = {
        "early": (name, task, HEADER),
        "middle": (task, name, HEADER),
        "late": (task, HEADER, name),
        "terminal": (task, HEADER, name[:-1]),
    }
    return replace(row, prompt=" ".join(phrases[kind]), key=kind + "-" + row.key)


def samples(kind):
    shared = set(map(int, lex.selection().splitlines()))
    for i, q in enumerate(base.task.samples("pair")):
        if (len(q.name) == 2) == (i in shared):
            raise ValueError("unexpected held vocabulary rows")
        yield q if i in shared else render(q, kind)


def corpus(kind):
    rows = list(samples(kind))
    text = "".join(f"{r.prompt}\t{r.answer}\n" for r in rows)
    panel = list(base.task.panel())
    assert len(rows) == 8064 and {q.name for q in rows}.isdisjoint(q.name for q in panel)
    assert {q.prompt for q in rows}.isdisjoint(q.prompt for q in base.prompts())
    assert {q.answer for q in rows}.isdisjoint(q.answer for q in base.prompts())
    assert len({q.prompt: q.answer for q in rows}) == len({(q.prompt, q.answer) for q in rows})
    return text


def questions():
    return [render(q, kind) for kind in ARMS for q in base.task.panel()]


def prepare(root, binary, arm):
    root.mkdir(exist_ok=False, parents=True)
    (root / "train.tsv").write_text(corpus(arm), encoding="utf-8")
    (root / "words.txt").write_text(lex.selection(), encoding="ascii")
    ports, _ = lex.coverage.read(binary, root / "train.tsv", 256, [], lexicon="words.txt")
    digest = p.sha("".join(f"{i}\t{r.text.hex()}\n" for i, r in enumerate(ports)))
    counts = (sum(r.prompt + r.answer for r in ports) - 8064, sum(r.answer for r in ports))
    if digest != lex.PORTS:
        raise ValueError("direct ports changed")
    return counts


def counts(arm):
    return 340747 - (2688 if arm == "terminal" else 0), 53527


def recipe(seed, ticks=2, wait=0, cells="base"):
    if ticks not in (1, 2, 3) or wait not in (0, 1, 2, 3):
        raise ValueError("unexpected timing")
    settings = lex.recipe(seed, 2, cells)
    settings[5] = ticks
    if wait:
        settings.extend(["--response-wait", wait])
    return settings


def fit(args):
    root = args.train
    if prepare(root, args.binary, args.arm) != counts(args.arm):
        raise ValueError("the training budget changed")
    ticks = getattr(args, "ticks", 2)
    wait = getattr(args, "response_wait", 0)
    cells = getattr(args, "cells", "base")
    args.label = f"distance-{args.arm}-{args.seed}"
    if (ticks, wait, cells) != (2, 0, "base"):
        args.label += f"-t{ticks}w{wait}-{cells}"
    args.checkpoint = base.jobs.train(
        root,
        recipe(args.seed, ticks, wait, cells),
        binary=args.binary,
        device=args.device,
        checkpoint_every=6,
    )
    with args.checkpoint.with_suffix(".tsv").open() as f:
        curve = list(csv.DictReader(f, delimiter="\t"))
    meta = json.loads(args.checkpoint.with_suffix(".meta").read_text())
    out = base.engines.direct(args, base.prompts())
    out["panel"] = [base.w.base.ALL, base.w.PANEL, base.PANEL]
    out["distance"] = {
        "arm": args.arm,
        "seed": args.seed,
        "ticks": ticks,
        "wait": wait,
        "cells": cells,
        "metadata": meta,
        "curve": curve,
        "ports": lex.PORTS,
        "test": base.engines.direct(args, questions()),
        "practice": base.engines.direct(args, [q for q in samples(args.arm) if len(q.name) == 2]),
    }
    return out


def metrics(qs, rows):
    marks = [p.grade(q, r) for q, r in zip(qs, rows, strict=True)]
    return [sum(x[k] for x in marks) for k in ("name", "op", "number", "correct", "length")]


def by_name(qs, grades):
    groups = {}
    for q, g in zip(qs, grades, strict=True):
        if q.op in groups.setdefault(q.name, {}):
            raise ValueError("duplicate operation")
        groups[q.name][q.op] = g["correct"]
    if len(groups) != 64 or any(
        set(values) != set(p.OPS) or name[::-1] not in groups for name, values in groups.items()
    ):
        raise ValueError("incomplete name coverage")
    complete = {n for n, values in groups.items() if all(values.values())}
    return (
        len(complete),
        sum(n < n[::-1] and n[::-1] in complete for n in complete),
        sum(not any(v.values()) for v in groups.values()),
    )


def score(result):
    block = result["distance"]
    name = block["arm"]
    m, c = block["metadata"], block["curve"][-1]
    t, a = counts(name)
    ticks, wait, cells = block.get("ticks", 2), block.get("wait", 0), block.get("cells", "base")
    expected = recipe(block["seed"], ticks, wait, cells)
    options = ["--device", str(m["device"]), "batch"] + (
        ["--response-wait", str(wait)] if wait else []
    )
    if (
        result["options"] != options
        or m["lexicon_sha256"] != p.sha(lex.selection())
        or m["sha256"] != result["sha256"]
        or m["engine_sha256"] != result["engine_sha256"]
        or block["ports"] != lex.PORTS
        or m["settings"] != list(map(str, expected))
        or int(c["transitions"]) != t * 18
        or int(c["targets"]) != a * 18
    ):
        raise ValueError("training or evaluation mismatch")
    pairs = [tuple(s.split("\t")) for s in corpus(name).splitlines()]
    base.audit.inspect_run(m, block["curve"], [], pairs, [], "practice")
    for record in (block["practice"], block["test"]):
        if (
            any(record[k] != result[k] for k in ("sha256", "engine_sha256", "options"))
            or min(record[k] for k in ("peak_rss_kib", "elapsed_s", "cpu_s")) <= 0
        ):
            raise ValueError("wrong checkpoint or evaluation")
    print(
        "train",
        name,
        block["seed"],
        c["update"],
        c["transitions"],
        c["targets"],
        c["train_nll"],
        c["neurons"],
        c["edges"],
        m["elapsed_s"],
        m["peak_rss_kib"],
        m["sampled_peak_mib"],
    )
    print(
        "arm name/operator/number/correct/limit, both-name/both-correct, two-port correct/both-correct, complete names/pairs/failed names"
    )
    print(
        "seen",
        *metrics([q for q in samples(name) if len(q.name) == 2], block["practice"]["records"]),
    )
    cases = questions()
    rows = block["test"]["records"]
    if len(cases) != len(rows):
        raise ValueError("truncated held-out panel")
    for j, k in enumerate(ARMS):
        start = j * 512
        part = cases[start : start + 512]
        outs = rows[start : start + 512]
        grades = [p.grade(q, r) for q, r in zip(part, outs, strict=True)]
        separate = [
            g
            for q, g in zip(part, grades, strict=True)
            if q.name not in lex.SINGLE and q.name[::-1] not in lex.SINGLE
        ]
        assert len(separate) == 448

        def paired(gs, key):
            return sum(a[key] * b[key] for a, b in zip(gs[::2], gs[1::2], strict=True))

        print(
            k,
            *metrics(part, outs),
            paired(grades, "name"),
            paired(grades, "correct"),
            sum(q["correct"] for q in separate),
            paired(separate, "correct"),
            *by_name(part, grades),
        )
    return base.score(result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--arm", choices=ARMS)
    cli.add_argument("--seed", type=int, default=16464)
    cli.add_argument("--device", type=int, default=0)
    cli.add_argument("--ticks", type=int, choices=(1, 2, 3), default=2)
    cli.add_argument("--response-wait", type=int, choices=range(4), default=0)
    cli.add_argument("--cells", choices=lex.CELLS, default="base")
    cli.add_argument("--binary", type=Path, default=Path("target/release/examples/neural_dialog"))
    cli.set_defaults(plain=False)
    args = cli.parse_args()
    if args.train:
        if not args.arm or args.archive.exists():
            cli.error("specify --arm and a fresh destination")
        data = fit(args)
        archive.write(args.archive, data)
    score(archive.read(args.archive))
