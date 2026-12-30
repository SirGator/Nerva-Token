"""Attribute paired successes to following the instruction or sticking to one answer.

The two allowed results are only supplied to this offline scorer. At inference
the direct model generates unrestricted output with or without a terminal event.
"""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path

import dialog_assistant_practice as trainer

b, t = trainer.b, trainer.t
STATES = ("both", "left", "right", "swapped", "outside")
CHANGES = ("instruction", "content")
SAME = {"python", "evidence"}


def classify(q, p, y, z):
    if q.task != p.task or q.answer == p.answer:
        raise ValueError("the two correct actions must differ")

    def choice(row):
        ok = [b.correct(case, row["text"], row["stop"]) for case in (q, p)]
        if all(ok):
            raise ValueError("equivalent targets in a forced change")
        if not any(ok):
            return None
        return ok.index(True)

    key = (choice(y), choice(z))
    return {(0, 1): "both", (0, 0): "left", (1, 1): "right", (1, 0): "swapped"}.get(key, "outside")


def assess(items, records):
    """Treat one instruction reversal as a unit, independently of position."""
    flags = b.flags(items, records)
    if not items or len(items) % 4:
        raise ValueError("need complete quartets")
    scores = {}
    for i in range(0, len(items), 4):
        rows = items[i : i + 4]
        task = rows[0].task
        prefix = rows[0].key.rsplit("-", 2)[0]
        if task not in t.TASKS or any(
            q.task != task or q.key != f"{prefix}-{rev}-{bit}"
            for q, (rev, bit) in zip(rows, product(range(2), repeat=2), strict=True)
        ):
            raise ValueError("quartet order or membership mismatch")
        if any((rows[j].answer == rows[j + 2].answer) != (task in SAME) for j in (0, 1)):
            raise ValueError("unexpected control of the content reversal")
        a = scores.setdefault(task, Counter())
        a["individual"] += sum(flags[i : i + 4])
        a["quarters"] += int(all(flags[i : i + 4]))
        for metric, pairs in (("instruction", ((0, 1), (2, 3))), ("content", ((0, 2), (1, 3)))):
            for u, v in pairs:
                if metric == "content" and task in SAME:
                    a["invariant"] += int(flags[i + u] and flags[i + v])
                    continue
                tag = classify(rows[u], rows[v], records[i + u], records[i + v])
                a[metric, tag] += 1
                hits = int(flags[i + u]) + int(flags[i + v])
                a[metric, "partial_outside"] += int(tag == "outside" and hits == 1)
        for y in records[i : i + 4]:
            a["empty"] += int(y["stop"] == "stop" and not y["text"].strip())
            a["length"] += int(y["stop"] == "length")
    return scores


def metrics(sections, outputs):
    scores = {}
    for k in ("seen", "pair", "phrase", "new"):
        if k not in sections:
            continue
        selected = [
            (q, y) for q, y in zip(sections[k], outputs[k], strict=True) if q.task != "read"
        ]
        items, records = zip(*selected, strict=True)
        for task, m in assess(items, records).items():
            for metric in CHANGES:
                if metric == "content" and task in SAME:
                    continue
                observed = sum(m[metric, key] for key in STATES)
                single = m[metric, "left"] + m[metric, "right"] + m[metric, "partial_outside"]
                if observed != 48 or 2 * m[metric, "both"] + single != m["individual"]:
                    raise ValueError("unbalanced answers or inconsistent scores")
            scores[k, task] = m
    return scores


def describe(label, sections, outputs):
    scores = metrics(sections, outputs)
    for (panel, task), a in scores.items():
        c = "invariant" if task in SAME else ("content", "both")
        print(
            label,
            panel,
            task,
            a["individual"],
            *(a["instruction", s] for s in STATES),
            a["instruction", "partial_outside"],
            a[c],
            a["quarters"],
            a["empty"],
            a["length"],
        )
    return scores


def report(record, path):
    trainer.report(record, path)
    panels = trainer.profiles(path)
    for epoch, obs in zip(trainer.STAGES, record["stages"], strict=True):
        describe(f"{record['arm']}-{epoch}", panels, obs["answers"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", nargs="*", type=Path)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--reference", type=Path)
    args = cli.parse_args()
    if not (args.archive or args.reference):
        cli.error("specify an archive or a local reference result")
    print(
        "net panel task individual both left right swapped outside one-outside content quarters empty limit"
    )
    for path in args.archive:
        report(b.read(path), args.data)
    if args.reference:
        describe("qwen", b.panels(args.data), b.reference(args.reference, args.data))
