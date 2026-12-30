"""Audit one crossed plasticity study and compare matched answers to the local reference."""

import argparse
from collections import Counter
from pathlib import Path

import dialog_assistant_practice as trainer

b, t = trainer.b, trainer.t
ARMS = ("fixed", "oja", "structure", "all")


def groups(values):
    if not values or len(values) % 4:
        raise ValueError("use complete quartets")
    return [all(values[i : i + 4]) for i in range(0, len(values), 4)]


def wins(sections, answers):
    flags = {k: b.flags(sections[k], answers[k]) for k in b.SECTIONS}
    if [q.answer for q in sections["pair"]] != [q.answer for q in sections["phrase"]]:
        raise ValueError("different expected responses")
    flags["both"] = [x and y for x, y in zip(flags["pair"], flags["phrase"], strict=True)]
    flags["eight"] = groups(flags["both"])
    flags["new4"] = groups(flags["new"])
    return flags


def effects(counts):
    """Two simple effects per mechanism, then their common difference."""
    f, o, s, a = (counts[k] for k in ARMS)
    return o - f, a - s, s - f, a - o, (a - s) - (o - f)


def gained(totals):
    return totals["eight"] >= 20 and totals["new4"] >= -4 and totals["read"] >= -2


def overlap(ref, other):
    stats = Counter(zip(ref, other, strict=True))
    return tuple(stats[k] for k in ((True, True), (True, False), (False, True), (False, False)))


def transitions(label, before, after):
    for k in before:
        print(label, k, "both lost gained neither", *overlap(before[k], after[k]))


def design(data):
    if set(data) != set(ARMS):
        raise ValueError("incomplete plasticity comparison")
    matched = None
    for name in ARMS:
        trial = data[name]
        if (trial["arm"], trial["seed"]) != (name, trainer.SEED):
            raise ValueError("wrong treatment or initialization")
        meta = trial["meta"]
        signature = tuple(meta[k] for k in ("engine_sha256", "training_sha256", "device"))
        if matched is not None and matched != signature:
            raise ValueError("different training data, device or executable")
        matched = signature


def summary(label, sections, answers):
    out = wins(sections, answers)
    _, totals, joint = trainer.scores({"answers": answers}, sections)
    if sum(joint.values()) != sum(out["eight"]) or totals["new"]["groups"] != sum(out["new4"]):
        raise ValueError("conditional success mismatch")
    print(
        label,
        "right",
        *(f"{k}={sum(v)}/{len(v)}" for k, v in out.items()),
        "passed",
        trainer.objective(totals, joint),
    )
    for key in t.TASKS:

        def tally(metric, panel="pair", stride=1, key=key):
            rows = sections[panel][::stride]
            return sum(ok for q, ok in zip(rows, out[metric], strict=True) if q.task == key)

        print(
            label,
            key,
            *(tally(k) for k in ("pair", "phrase", "both")),
            joint[key],
            tally("new4", "new", 4) if key in t.NOVEL else "-",
        )
    return out


def report(directory, root, reference=None):
    data = {n: b.read(directory / f"{n}-{trainer.SEED}.json.gz") for n in ARMS}
    design(data)
    sections = b.panels(root)
    results = {}
    for arm, record in data.items():
        trainer.report(record, root)
        obs = record["stages"]
        results[arm] = summary(arm, sections, obs[-1]["answers"])
        previous = wins(sections, obs[1]["answers"])
        transitions(arm + " 12-to-24", previous, results[arm])
    deltas = {}
    for k in results["all"]:
        counts = {n: sum(v[k]) for n, v in results.items()}
        deltas[k] = counts["all"] - counts["fixed"]
        print("effects", k, "local[-,+] growth[-,+] interaction", *effects(counts))
    print("all minus fixed", deltas, "passed", gained(deltas))
    transitions("fixed-to-all", results["fixed"], results["all"])
    if reference is not None:
        answers = b.reference(reference, root)
        ref = summary("qwen", sections, answers)
        transitions("all-to-qwen", results["all"], ref)
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--reference", type=Path)
    args = cli.parse_args()
    report(args.archive, args.data, args.reference)
