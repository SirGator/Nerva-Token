"""Pair each paraphrase with the original prompt after exactly the extra elapsed time."""

import argparse
import base64
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

import dialog_assistant_signal as signal

trainer, b, paths = signal.trainer, signal.b, signal.paths
RIVER = "Der Fluss zieht ruhig durch die Wiesen. In den Bäumen am Ufer sitzen Vögel und beobachten das Wasser. "
WINTER = "Die Nacht ist kalt. Über den Dächern der Stadt liegt Schnee und am Himmel sind schon die Sterne zu sehen. "
SPACE = " " * 40
TRIALS = {
    "bare": ("intact", SPACE),
    "reset": ("reset", RIVER),
    "silent": ("silent", SPACE),
    "space": ("intact", SPACE),
    "river": ("intact", RIVER),
    "winter": ("intact", WINTER),
    "dry": ("dry", RIVER),
    "cells": ("cells", RIVER),
    "traces": ("traces", RIVER),
}
MANDATORY = ("bare", "reset")
CMD = ["--device", "0", "history"]


def gaps(items, rows):
    result = defaultdict(list)
    for i, (p, q, y, z) in enumerate(
        zip(items["pair"], items["phrase"], rows["pair"], rows["phrase"], strict=True)
    ):
        if (p.key.replace("-pair-", "-phrase-"), p.answer, p.task) != (q.key, q.answer, q.task):
            raise ValueError("unmatched paraphrase")
        extra = z["prompt_tokens"] - y["prompt_tokens"]
        if not 7 <= extra <= 34:
            raise ValueError("unexpected extra duration")
        result[extra].append(i)
    return dict(sorted(result.items()))


def groups(delta):
    for name, (mode, text) in TRIALS.items():
        for extra, indices in delta.items():
            yield name, mode, text, 0 if name == "bare" else extra, indices


def request(items, delta):
    out = []
    for _, mode, text, n, ids in groups(delta):
        out.append(f"{mode}\t{text.encode().hex()}\t{n}\t{len(ids)}\n")
        for i in ids:
            q = items[i]
            out.append(f"{q.limit}\t{q.prompt.encode().hex()}\n")
    return "".join(out)


def capture(record, sections, root, binary):
    m = record["meta"]
    net = root / (trainer.training.recipe_stem(m["settings"]) + ".nvt")
    digest = b.engines.digest
    if (digest(net), digest(binary), digest(root / "train.tsv")) != tuple(
        m[k] for k in ("sha256", "engine_sha256", "training_sha256")
    ):
        raise ValueError("expected original graph and runtime")
    ports, stimuli = trainer.lex.coverage.read(
        binary, root / "train.tsv", trainer.lex.STANDARD, [RIVER, WINTER, SPACE]
    )
    if ports != trainer.expected_ports():
        raise ValueError("changed direct ports")
    delta = gaps(sections, record["stages"][-1]["answers"])
    args = request(sections["pair"], delta)
    result = paths.replay([binary, *CMD, net], args, lambda lines: lines.read().encode("ascii"))
    return dict(result, engine=digest(binary), model=digest(net), cmd=CMD, stimuli=stimuli)


def check_header(line, mode, n, count):
    if list(map(int, line.split("\t"))) != [n, 0 if mode == "reset" else 2 * n, count]:
        raise ValueError("unmatched timing or trial count")


def decode(probe, record, items):
    m = record["meta"]
    rows = record["stages"][-1]["answers"]
    delta = gaps(items, rows)
    ports = trainer.expected_ports()
    signal.check_words(probe["stimuli"], [RIVER, WINTER, SPACE], ports)
    if (
        probe["engine"] != m["engine_sha256"]
        or probe["model"] != m["sha256"]
        or probe["cmd"] != CMD
        or probe["inputs"] != b.sha(request(items["pair"], delta))
        or min(probe["costs"][k] for k in ("elapsed_s", "cpu_s", "peak_rss_kib")) <= 0
        or any(
            len(ids) < max(delta) or any(not ports[i].prompt for i in ids)
            for ids in probe["stimuli"].values()
        )
    ):
        raise ValueError("changed graph, requests, profiles or unknown prefix ports")
    chunks = iter(base64.b64decode(probe["records"], validate=True).decode("ascii").splitlines())
    responses = {label: [None] * len(items["pair"]) for label in TRIALS}
    for label, mode, _, n, ids in groups(delta):
        check_header(next(chunks), mode, n, len(ids))
        for i in ids:
            q = items["pair"][i]
            row = b.engines.decode(q, next(chunks))
            trainer.lex.verify_answer(row, ports, q.limit)
            if row["prompt_tokens"] != rows["pair"][i]["prompt_tokens"]:
                raise ValueError("different request length")
            responses[label][i] = row
    if next(chunks, None) is not None:
        raise ValueError("unexpected answers")
    for label, v in responses.items():
        b.record_keys(v)
        b.flags(items["pair"], v)
        if label in MANDATORY and v != rows["pair"]:
            raise ValueError("baseline changed")
    return responses


def repeated(ids):
    return any(i >= 2 and sum(1 for _ in v) >= 4 for i, v in groupby(ids))


def compare(before, after, trial):
    n = Counter()
    for a, c, p in zip(before, after, trial, strict=True):
        n["right"] += p
        n["target"] += c
        n["rephrase_lost"] += a and not c
        n["survived"] += a and c
        n["lost_also"] += a and not c and not p
        n["survivor_lost"] += a and c and not p
        n["gained"] += not a and p
    return n


def criterion(n):
    return (
        n["lost_also"] >= (3 * n["rephrase_lost"] + 3) // 4
        and n["survivor_lost"] <= (n["survived"] + 3) // 4
        and abs(n["right"] - n["target"])
        <= (n["rephrase_lost"] + n["survived"] - n["target"] + 4) // 5
    )


def report(probe, record, items):
    rows = record["stages"][-1]["answers"]
    original, new = [b.flags(items[k], rows[k]) for k in ("pair", "phrase")]
    results = decode(probe, record, items)
    print(
        record["arm"], probe["costs"], "gaps", [(k, len(v)) for k, v in gaps(items, rows).items()]
    )
    print("case right lost_also survivor_lost gained limit repeats complete4 by_task criterion")
    for name, v in {**results, "phrase": rows["phrase"]}.items():
        panel = items["phrase" if name == "phrase" else "pair"]
        stats = b.detail(panel, v)
        n = compare(original, new, b.flags(panel, v))
        print(
            name,
            *[n[k] for k in ("right", "lost_also", "survivor_lost", "gained")],
            sum(z["stop"] == "length" for z in v),
            sum(repeated(z["ids"]) for z in v),
            sum(x["groups"] for x in stats.values()),
            *[s["right"] for s in stats.values()],
            criterion(n) if name not in ("bare", "reset", "phrase") else "-",
        )
    return results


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
    panels = b.panels(args.data)
    if args.graphs:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh destination")
        b.save(args.archive, capture(record, panels, args.graphs, args.binary))
    report(b.read(args.archive), record, panels)
