"""Separate use of a new name as evidence from emitting its spelling."""

import argparse
from collections import Counter
from pathlib import Path

import dialog_assistant_signal as s

b, t, trainer = s.b, s.t, s.trainer


def questions():
    return [q for q in t.panel() if "-new-" in q.key]


def exposure(folder):
    signal = b.read(folder / f"signal-all-{trainer.SEED}.json.gz")
    ports = trainer.expected_ports()
    idx = {w: signal["sequences"][w] for w in t.NEW}
    s.check_words(idx, t.NEW, ports)
    if any(w in q.prompt or w in q.answer for w in t.NEW for q in t.training()):
        raise ValueError("a synthetic exercise exposes a test name")
    positive = [a.text for a in ports if a.answer and a.text]
    return {
        w: (
            len(ids),
            min(ports[i].answer for i in ids),
            trainer.lex.coverage.shortest(w.encode(), positive),
        )
        for w, ids in idx.items()
    }


def spelling(q, row):
    if q.task not in ("word", "change") or q.answer not in t.NEW:
        raise ValueError("not a spelling question")
    text = row["text"].strip()
    mentioned = {w for w in t.NEW if w in text}
    single = mentioned == {q.answer}
    return Counter(
        mentioned=q.answer in mentioned,
        unique=single,
        finished_unique=single and row["stop"] == "stop",
        multiple=len(mentioned) > 1,
        old=text in t.NAMES or text in t.THINGS,
    )


def scores(items, rows):
    data = b.detail(items, rows)
    for q, r in zip(items, rows, strict=True):
        if q.task in ("word", "change"):
            data[q.task].update(spelling(q, r))
    return data


def source(folder, arm):
    items = questions()
    if arm == "qwen":
        record = b.read(folder / "qwen-new.json.gz")
        b.audit_ref(record, items)
        return record["records"]
    d = b.read(folder / f"{arm}-{trainer.SEED}.json.gz")
    if (d["arm"], d["seed"]) != (arm, trainer.SEED) or d["meta"]["settings"] != list(
        map(str, trainer.recipe(arm, trainer.SEED))
    ):
        raise ValueError("wrong graph")
    endpoint = d["stages"][-1]
    if endpoint["sha256"] != d["meta"]["sha256"] or endpoint["options"] != [
        "--device",
        "0",
        "batch",
    ]:
        raise ValueError("unmatched endpoint")
    rows = endpoint["answers"]["new"]
    ports = trainer.expected_ports()
    for q, row in zip(items, rows, strict=True):
        trainer.lex.verify_answer(row, ports, q.limit)
    return rows


def report(folder):
    print("length, minimum exposure, shortest spelling using positive controls", exposure(folder))
    for arm in (*trainer.ARMS, "qwen"):
        results = scores(questions(), source(folder, arm))
        for task, row in results.items():
            print(arm, task, dict(row))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    report(cli.parse_args().folder)
