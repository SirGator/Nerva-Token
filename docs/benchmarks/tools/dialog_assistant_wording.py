"""Cross one changed input neuron with the order of two clauses at constant length."""

import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path

import dialog_assistant_signal as signal

trainer, b, t = signal.trainer, signal.b, signal.t
TASKS = ("word", "expression", "identifier")
STYLES = ("source", "lexeme", "order", "both")


def choices(q):
    """Render the matched test from existing content splits and gold operations."""
    if q.task == "word":
        i, _, flip, bit = map(int, q.key.split("-")[2:])
        pair = t.pairs(True)[i]
        a, z = (t.THINGS[n] for n in (pair[::-1] if flip else pair))
        base, answer = t.select(a, z, bit, 0)
        clause, content = base.split(". ", 1)
        u = clause + "."
        v = u.replace("Nenne ", "Schreibe ")
        initial = True
    elif q.task in ("expression", "identifier"):
        name, op, n = b.programs.parts(q.answer)
        base, answer = t.expression(name, n, t.OPS.index(op), 0)
        content = base.removesuffix(" Nur den Python-Ausdruck.")
        u, v = "Nur den Python-Ausdruck.", "Nenne den Python-Ausdruck."
        initial = False
    else:
        raise ValueError("unrecognized matched task")
    if answer != q.answer:
        raise ValueError("changed desired output")
    out = []
    for head, first in ((u, initial), (v, initial), (u, not initial), (v, not initial)):
        text = head + " " + content if first else content + " " + head
        out.append(replace(q, prompt=text))
    if out[0].prompt != base:
        raise ValueError("changed familiar question")
    return out


def panels():
    rows = [choices(q) for task in TASKS for q in t.cases(task, "pair")]
    out = dict(zip(STYLES, zip(*rows, strict=True), strict=True))
    seen = {q.prompt for q in t.training()}
    tests = {q.prompt for group in out.values() for q in group}
    if len(tests) != 1152 or seen & tests:
        raise ValueError("non-unique or trained test questions")
    return out


def validate(seq):
    a, b, c, d = seq
    if len({len(v) for v in seq}) != 1 or Counter(a) != Counter(c) or Counter(b) != Counter(d):
        raise ValueError("changed length or token count")
    changes = []
    for x, y in ((a, b), (c, d)):
        changes.append([(i, j) for i, j in zip(x, y, strict=True) if i != j])
    if len(changes[0]) != 1 or changes[0] != changes[1] or a == c or b == d:
        raise ValueError("expected exactly one matching input change")


def check(panel, sequences, ports):
    signal.check_words(sequences, {q.prompt for rows in panel.values() for q in rows}, ports)
    for group in zip(*(panel[s] for s in STYLES), strict=True):
        ids = [sequences[q.prompt] for q in group]
        validate(ids)
        if any(ports[i].prompt == 0 for v in ids for i in v):
            raise ValueError("untrained port")


def capture(record, root, binary, *, cases=panels, verify=check, lexicon=None):
    m = record["meta"]
    net = root / (trainer.training.recipe_stem(m["settings"]) + ".nvt")
    digest = b.engines.digest
    if (digest(net), digest(binary), digest(root / "train.tsv")) != tuple(
        m[k] for k in ("sha256", "engine_sha256", "training_sha256")
    ):
        raise ValueError("unexpected frozen graph")
    p = cases()
    words = [q.prompt for v in p.values() for q in v]
    ports, idx = trainer.lex.coverage.read(
        binary, root / "train.tsv", trainer.lex.STANDARD, words, lexicon=lexicon
    )
    expected = trainer.expected_ports()
    if lexicon is None:
        if ports != expected:
            raise ValueError("changed token inventory")
    elif digest(root / lexicon) != m["lexicon_sha256"] or [p.text for p in ports] != [
        p.text for p in expected
    ]:
        raise ValueError("changed lexicon or assigned ports")
    verify(p, idx, ports)
    obs = trainer.assay(net, p, binary, "wording", final=True)
    return {"arm": record["arm"], "sequences": idx, "probe": obs}


def summary(rows):
    a, x, y, d = [sum(r) for r in rows]
    both = [all(t) for t in zip(*rows, strict=True)]
    if not both or len(both) % 4:
        raise ValueError("unfinished group")
    return [
        a,
        x,
        y,
        d,
        x - y,
        a - x - y + d,
        sum(both),
        sum(all(both[i : i + 4]) for i in range(0, len(both), 4)),
    ]


def report(probe, record):
    p = panels()
    ports = trainer.expected_ports()
    check(p, probe["sequences"], ports)
    obs = probe["probe"]
    if probe["arm"] != record["arm"] or obs["external"] != record["stages"][-1]["external"]:
        raise ValueError("mismatched graph or changed control output")
    trainer.verify_stage(obs, p, ports, record["meta"], True)
    result = {task: [] for task in TASKS}
    original = {r["key"]: r for r in record["stages"][-1]["answers"]["pair"]}
    repeats = 0
    for style in STYLES:
        rows = obs["answers"][style]
        flags = b.flags(p[style], rows)
        for q, z in zip(p[style], rows, strict=True):
            if z["prompt_tokens"] != 1 + len(probe["sequences"][q.prompt]):
                raise ValueError("incorrect number of token events")
            if z["prompt_sha256"] == original[q.key]["prompt_sha256"]:
                if z != original[q.key]:
                    raise ValueError("different reply to identical input")
                repeats += 1
        for task in TASKS:
            result[task].append([v for q, v in zip(p[style], flags, strict=True) if q.task == task])
    print(
        "seconds CPU KiB duplicates", obs["elapsed_s"], obs["cpu_s"], obs["peak_rss_kib"], repeats
    )
    print("arm task original lexeme order both difference interaction all4 all16")
    for task, rows in result.items():
        print(probe["arm"], task, *summary(rows))
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("training", type=Path)
    cli.add_argument("--graphs", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--data", type=Path, required=True)
    args = cli.parse_args()
    record = b.read(args.training)
    trainer.report(record, args.data)
    if args.graphs:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        b.save(args.archive, capture(record, args.graphs, args.binary))
    report(b.read(args.archive), record)
