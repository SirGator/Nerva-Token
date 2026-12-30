"""Trace one-to-one token ports, the training budget and spellable strings."""

import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import dialog_assistant_transfer as b
import dialog_coverage as coverage
from dialog_interleave import format_pairs

SIZES = (0, 128, 256, 384, 512, 768, 1024)
STANDARD = 384
CORE = 192
TRAIN_SHA = "272dfb6c10096f08e4f4c8c4a5b34f3664e4fc6ae9f5d72529ba01d600d75416"


def exercises(data):
    all_rows = b.t.training() + b.reading.inventory(data)[0]
    dataset = [(x.prompt, x.answer) for x in all_rows]
    if len({q for q, _ in dataset}) != 12544 or b.sha(format_pairs(dataset)) != TRAIN_SHA:
        raise ValueError("practice file changed")
    return dataset


def summarise(ports, core=CORE):
    transitions = sum(p.answer + p.prompt for p in ports) - ports[0].prompt
    # Degree 40. Count contacts before births, pruning and synaptogenesis.
    cells = 2 * len(ports) + core
    edges = 85 * len(ports) + 20 * core
    return {
        "ports": len(ports),
        "inputs": sum(bool(p.text and p.prompt) for p in ports),
        "outputs": sum(bool(p.text and p.answer) for p in ports),
        "answers": sum(p.answer for p in ports),
        "transitions": transitions,
        "initial_cells": cells,
        "initial_edges": edges,
        "edge_steps": 2 * edges * transitions,
    }


def vocabulary(table, expected):
    it = iter(
        [
            f"{i}\t{prompts}\t{targets}\t{hexcode}"
            for i, (prompts, targets, hexcode) in enumerate(table)
        ]
        + ["--"]
    )
    ports, _ = coverage.parse(it, [])
    if len(ports) != expected + 258 or ports[0].prompt != 12544:
        raise ValueError("unexpected port population")
    return ports


def encoded_inventory(binary, source, merges, rows):
    items = sorted({x.prompt for x in rows} | {x.answer for x in rows})
    ports, enc = coverage.read(binary, source, merges, items)
    lengths = [len(enc[q.prompt]) + 1 + len(enc[q.answer]) for q in rows]
    if sum(lengths) != summarise(ports)["transitions"] or sum(
        len(enc[q.answer]) + 1 for q in rows
    ) != sum(p.answer for p in ports):
        raise ValueError("individually encoded rows do not match training")
    return {
        "merges": merges,
        "table": [[p.prompt, p.answer, p.text.hex()] for p in ports],
        "lengths": sorted(Counter(lengths).items()),
        "atomic": {k: sum(len(enc[q.answer]) == 1 for q in rows if q.task == k) for k in b.t.TASKS},
    }


def verify_entry(data):
    merges = data["merges"]
    if merges not in SIZES:
        raise ValueError("unsupported vocabulary size")
    ports = vocabulary(data["table"], merges)
    sizes = data["lengths"]
    if (
        not sizes
        or any(s <= 0 or n <= 0 for s, n in sizes)
        or sum(n for s, n in sizes) != 12544
        or sum(s * n for s, n in sizes) != summarise(ports)["transitions"]
        or set(data["atomic"]) != set(b.t.TASKS)
        or any(not 0 <= a <= 1536 for a in data["atomic"].values())
    ):
        raise ValueError("token length or target coverage mismatch")
    return ports


def spellable(ports, items):
    """Can a literal label use only ports ever trained as a positive answer?"""
    observed = {p.text for p in ports if p.text and p.answer}
    sub = {}
    for q in items:
        if q.answer not in sub:
            sub[q.answer] = coverage.shortest(q.answer.encode(), observed)
    by = {}
    for q in items:
        c = by.setdefault(q.task, Counter())
        c["n"] += 1
        n = sub[q.answer]
        c["reachable"] += int(n is not None and n < q.limit)
        c["atomic"] += int(q.answer.encode() in observed)
    return by


def verify_answer(row, ports, limit):
    ids = row["ids"]
    if (
        len(ids) != row["tokens"]
        or not 1 <= len(ids) <= limit
        or any(type(i) is not int or not 0 <= i < len(ports) for i in ids)
        or any(i < 2 for i in ids[:-1])
    ):
        raise ValueError("invalid output ports")
    reason = ("invalid", "stop")[ids[-1]] if ids[-1] < 2 else "length"
    if reason == "length" and len(ids) != limit:
        raise ValueError("response lacks terminal event")
    raw = b"".join(ports[i].text for i in ids)
    try:
        text = raw.decode()
    except UnicodeDecodeError:
        reason = "invalid"
        text = raw.decode(errors="replace")
    if (
        row["text"] != text
        or row["stop"] != reason
        or row.get("raw_hex") != (raw.hex() if reason == "invalid" else None)
    ):
        raise ValueError("record does not match the output neuron sequence")


def show(archive, root):
    inventory = b.read(archive)
    if inventory["source"] != TRAIN_SHA or [r["merges"] for r in inventory["plans"]] != list(SIZES):
        raise ValueError("changed sweep")
    for record in inventory["plans"]:
        ports = verify_entry(record)
        print(record["merges"], summarise(ports), record["atomic"])
        if record["merges"] == STANDARD:
            for name, rows in b.panels(root).items():
                print(name, {k: dict(v) for k, v in spellable(ports, rows).items()})


def run(archive, binary, data):
    if archive.exists():
        raise FileExistsError(archive)
    rows = b.t.training() + b.reading.inventory(data)[0]
    archive.parent.mkdir(parents=True, exist_ok=True)
    stats = []
    with TemporaryDirectory() as temp:
        file = Path(temp) / "train.tsv"
        file.write_text(format_pairs(exercises(data)), encoding="utf-8")
        for size in SIZES:
            record = encoded_inventory(binary, file, size, rows)
            stats.append(record)
            print(size, summarise(verify_entry(record)), flush=True)
    b.save(archive, {"source": TRAIN_SHA, "engine": b.engines.digest(binary), "plans": stats})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--binary", type=Path)
    args = cli.parse_args()
    if args.binary:
        run(args.archive, args.binary, args.data)
    show(args.archive, args.data)
