"""Secondary formatting sensitivity. Never override the preregistered exact scores."""

import argparse
import re
from collections import Counter
from pathlib import Path

import dialog_assistant_practice as trainer

b, t = trainer.b, trainer.t
STYLES = ("strict", "case", "markup", "markup_case")


def casing(item, text):
    return (
        item.answer in ("ja", "nein", "unbekannt")
        and item.task in ("order", "evidence")
        and text in (item.answer.capitalize(), item.answer.upper())
    )


def unwrap(text):
    """Allow just one wrapper around the complete string."""
    for pattern in (
        r"`([^`\n]+)`",
        r"\*\*([^*\n]+)\*\*",
        r"```(?:json|python|py|text|plaintext)?[ \t]*\r?\n([^`]+)\r?\n```",
    ):
        match = re.fullmatch(pattern, text, flags=re.IGNORECASE)
        if match:
            return match.group(1).strip()
    return None


def credit(q, y):
    if b.correct(q, y["text"], y["stop"]):
        return "strict"
    if y["stop"] != "stop":
        return y["stop"]
    text = y["text"].strip()
    if casing(q, text):
        return "case"
    plain = unwrap(text)
    if plain:
        if b.correct(q, plain, "stop"):
            return "markup"
        if casing(q, plain):
            return "markup_case"
    return "other"


def table(panel, records):
    exact = b.flags(panel, records)
    values = [credit(q, y) for q, y in zip(panel, records, strict=True)]
    if [v == "strict" for v in values] != exact:
        raise ValueError("primary evaluation changed")
    out = {}
    for task in dict.fromkeys(q.task for q in panel):
        subset = [v for q, v in zip(panel, values, strict=True) if q.task == task]
        score = Counter(subset)
        score["total"] = len(subset)
        score["relaxed"] = sum(score[k] for k in STYLES)
        if task != "read":
            if len(subset) % 4:
                raise ValueError("incomplete quartet")
            for key, allowed in (("primary", ("strict",)), ("secondary", STYLES)):
                score[key] = sum(
                    all(s in allowed for s in subset[i : i + 4]) for i in range(0, len(subset), 4)
                )
        out[task] = score
    return out


def show(label, part, items, answers):
    by = table(items, answers)
    for task, c in [*by.items(), ("total", sum(by.values(), Counter()))]:
        print(
            label,
            part,
            task,
            *(
                c[k]
                for k in (
                    "total",
                    *STYLES,
                    "relaxed",
                    "primary",
                    "secondary",
                    "length",
                    "invalid",
                    "other",
                )
            ),
        )
    return by


def rephrasing(items, answers, allowed):
    """Match the same request under two wordings before grouping by four."""
    left, right = (items[section] for section in t.HELD)
    for section in t.HELD:
        b.detail(items[section], answers[section])
    if not left or len(left) % 4 or len({q.key for q in left}) != len(left):
        raise ValueError("expected distinct requests in sets of four")
    transfers = Counter()
    agree = []
    for q, r, y, z in zip(left, right, answers["pair"], answers["phrase"], strict=True):
        if (q.key.replace("-pair-", "-phrase-"), q.task, q.answer) != (r.key, r.task, r.answer):
            raise ValueError("mismatched content")
        hits = (credit(q, y) in allowed, credit(r, z) in allowed)
        transfers[hits] += 1
        agree.append(all(hits))
    return (
        *(transfers[k] for k in ((True, True), (True, False), (False, True), (False, False))),
        sum(all(agree[i : i + 4]) for i in range(0, len(left), 4)),
    )


def report(folder, root, arms, panels, ref=True):
    sections = b.panels(root)
    values = {}
    for arm in arms:
        if arm == "qwen" or arm in values:
            raise ValueError("reserved or repeated label")
        record = b.read(folder / f"{arm}-{trainer.SEED}.json.gz")
        if record["arm"] != arm or record["seed"] != trainer.SEED:
            raise ValueError("different run")
        trainer.report(record, root)
        values[arm] = record["stages"][-1]["answers"]
    if ref:
        values["qwen"] = {}
        for section in panels:
            obs = b.read(folder / f"qwen-{section}.json.gz")
            b.audit_ref(obs, sections[section])
            values["qwen"][section] = obs["records"]
    print("model panel task n strict case markup both relaxed strict4 relaxed4 limit invalid other")
    for section in panels:
        for arm, answers in values.items():
            show(arm, section, sections[section], answers[section])
    if all(section in panels for section in t.HELD):
        print("model score both pair_only phrase_only neither complete_eight")
        for arm, answers in values.items():
            for kind, allowed in (("primary", ("strict",)), ("secondary", STYLES)):
                print(arm, kind, *rephrasing(sections, answers, allowed))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--arms", nargs="+", choices=trainer.ARMS, default=trainer.ARMS)
    cli.add_argument("--panels", nargs="+", choices=b.SECTIONS, default=b.SECTIONS)
    cli.add_argument("--no-reference", action="store_true")
    args = cli.parse_args()
    report(args.archive, args.data, args.arms, args.panels, not args.no_reference)
