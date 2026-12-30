"""Split failure to select the first word part from failure to continue to the second."""

import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path

import dialog_assistant_wording as d

trainer, b, t = d.trainer, d.b, d.t
TASKS = ("word", "change")
MASKS = {"bare": 0, "left": 1, "right": 2, "both": 3}


def pieces(q):
    index, _, flip, bit = map(int, q.key.split("-")[2:])
    words = t.THINGS if q.task == "word" else t.NAMES
    pos = t.pairs(True)[index]
    return (
        tuple((words[i], words[(i + 4) % 16]) for i in (pos[::-1] if flip else pos)),
        bit,
        index % 4,
    )


def render(q, mask):
    if q.task not in TASKS or mask not in MASKS.values():
        raise ValueError("unexpected question")
    parts, choice, style = pieces(q)
    words = [u + (v if mask & (1 << i) else "") for i, (u, v) in enumerate(parts)]
    text, answer = (t.select if q.task == "word" else t.change)(*words, choice, style)
    if not mask and (text, answer) != (q.prompt, q.answer):
        raise ValueError("different original")
    return replace(q, prompt=text, answer=answer)


def panels():
    rows = [q for key in TASKS for q in t.cases(key, "pair")]
    out = {label: [render(q, num) for q in rows] for label, num in MASKS.items()}
    text = {q.prompt for subset in out.values() for q in subset}
    if len(text) != 768 or text & {q.prompt for q in t.training()}:
        raise ValueError("non-exclusive tests")
    return out


def port_ids(ports):
    words = {q for team in (t.NAMES, t.THINGS) for q in team}
    wanted = {name.encode() for name in words}
    ids = {p.text: i for i, p in enumerate(ports) if p.text in wanted and p.prompt and p.answer}
    if len(ids) != 32:
        raise ValueError("missing one of the familiar word ports")
    return {name: ids[name.encode()] for name in words}


def check(panel, sequences, ports):
    d.signal.check_words(sequences, {q.prompt for v in panel.values() for q in v}, ports)
    ids = port_ids(ports)
    for group in zip(*panel.values(), strict=True):
        parts, _, _ = pieces(group[0])
        source = sequences[group[0].prompt]
        expand = {ids[u]: (i, ids[v]) for i, (u, v) in enumerate(parts)}
        if any(source.count(k) != 1 for k in expand):
            raise ValueError("ambiguous token boundaries")
        for q, mask in zip(group, MASKS.values(), strict=True):
            expected = []
            for j in source:
                expected.append(j)
                if j in expand:
                    i, suffix = expand[j]
                    if mask & (1 << i):
                        expected.append(suffix)
            if sequences[q.prompt] != expected:
                raise ValueError("extra content or changed segmentation")


def count(q, reply, mask, ids):
    parts, index, _ = pieces(q)
    a, z = parts[index]
    kind = (
        "bare"
        if not mask
        else "both"
        if mask == 3
        else "target"
        if mask & (1 << index)
        else "other"
    )
    hit = reply["ids"][0] == ids[a]
    return kind, Counter(
        n=1,
        right=b.correct(q, reply["text"], reply["stop"]),
        first=hit,
        early=reply["ids"] == [ids[a], 1],
        follows=reply["ids"][:2] == [ids[a], ids[z]],
        wrong=reply["ids"][0] == ids[parts[1 - index][0]],
    )


def criterion(target, other):
    return (
        target["first"] >= 24
        and 4 * target["early"] >= 3 * target["first"]
        and other["right"] >= target["right"] + 24
    )


def report(probe, record):
    p = panels()
    ports = trainer.expected_ports()
    check(p, probe["sequences"], ports)
    obs = probe["probe"]
    if probe["arm"] != record["arm"] or obs["external"] != record["stages"][-1]["external"]:
        raise ValueError("graph controls changed")
    trainer.verify_stage(obs, p, ports, record["meta"], True)
    base = {q["key"]: q for q in record["stages"][-1]["answers"]["pair"]}
    if any(v != base[v["key"]] for v in obs["answers"]["bare"]):
        raise ValueError("different baseline")
    ids = port_ids(ports)
    scores = {
        task: {kind: Counter() for kind in ("bare", "target", "other", "both")} for task in TASKS
    }
    full = {k: [] for k in TASKS}
    for label, rows in obs["answers"].items():
        stats = b.detail(p[label], rows)
        for task in TASKS:
            full[task].append(stats[task]["groups"])
        for q, z in zip(p[label], rows, strict=True):
            if z["prompt_tokens"] != len(probe["sequences"][q.prompt]) + 1:
                raise ValueError("changed number of stimuli")
            kind, x = count(q, z, MASKS[label], ids)
            scores[q.task][kind].update(x)
    print("seconds CPU KiB", obs["elapsed_s"], obs["cpu_s"], obs["peak_rss_kib"])
    for task, by in scores.items():
        for k, r in by.items():
            if r["n"] != 96:
                raise ValueError("expected 96 choices in every case")
            print(
                record["arm"],
                task,
                k,
                *[r[key] for key in ("first", "early", "follows", "wrong", "right")],
            )
        print("groups by physical side", full[task], "early", criterion(by["target"], by["other"]))
    return scores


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
        b.save(
            args.archive, d.capture(record, args.graphs, args.binary, cases=panels, verify=check)
        )
    report(b.read(args.archive), record)
