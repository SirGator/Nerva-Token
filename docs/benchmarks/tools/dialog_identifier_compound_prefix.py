"""Separate elapsed time, input content and transient state before a Python request."""

import argparse
import base64
from collections import Counter
from pathlib import Path

import dialog_identifier_compound_clarify as clarify
import dialog_word_order_paths as paths

ref, x, engines = clarify.ref, clarify.x, clarify.engines
PREFIXES = {
    "clarify": clarify.PREFIX,
    "reorder": "Ohne Markdown und ohne Zuweisung. ",
    "clouds": "Die Wolken ziehen über den Himmel. ",
    "request": "Gib die Antwort auf die folgende Aufgabe. ",
    "blank": " " * 24,
}
MODES = ("intact", "dry", "cells", "traces")
LENGTHS = (1, 2, 4, 8, 12, 16, 24, 32, 64)


def plan():
    yield "baseline", "intact", 0, " "
    yield "reset", "reset", 24, clarify.PREFIX
    for label, text in PREFIXES.items():
        for mode in MODES:
            yield label, mode, 24, text
    for length in LENGTHS:
        yield "delay", "silent", length, " " * length


def requests(panel):
    cases = "".join(f"{q.limit}\t{q.prompt.encode().hex()}\n" for q in panel)
    return "".join(
        f"{mode}\t{text.encode().hex()}\t{n}\t{len(panel)}\n" + cases for _, mode, n, text in plan()
    )


def inventory(binary, root, panel):
    words = [*PREFIXES.values(), *(q.prompt for q in panel)]
    inputs = [p + q.prompt for p in PREFIXES.values() for q in panel]
    ports, ids = x.lex.coverage.read(
        binary, root / "train.tsv", 256, words + inputs, lexicon="words.txt"
    )
    if any(ids[s + q.prompt] != ids[s] + ids[q.prompt] for s in PREFIXES.values() for q in panel):
        raise ValueError("encoding changed at prefix boundary")
    return {
        "ports": [v.text.hex() for v in ports],
        "counts": [v.prompt for v in ports],
        "codes": [ids[s] for s in words],
    }


def check(inventory, panel):
    ports = inventory["ports"]
    counts = inventory["counts"]
    if (
        len(ports) != 514
        or len(counts) != len(ports)
        or min(counts) < 0
        or x.p.sha("".join(f"{i}\t{v}\n" for i, v in enumerate(ports))) != x.lex.PORTS
    ):
        raise ValueError("changed input or output ports")
    words = [*PREFIXES.values(), *(q.prompt for q in panel)]
    codes = inventory["codes"]
    for s, ids in zip(words, codes, strict=True):
        if (
            not ids
            or not all(2 <= j < len(ports) for j in ids)
            or bytes.fromhex("".join(ports[j] for j in ids)) != s.encode()
        ):
            raise ValueError("invalid input sequence")
    by = dict(zip(PREFIXES, codes[: len(PREFIXES)], strict=True))
    unseen = {label: sum(counts[i] == 0 for i in ids) for label, ids in by.items()}
    if (
        any(len(ids) != 24 for ids in by.values())
        or unseen != {"clarify": 2, "reorder": 2, "clouds": 2, "request": 0, "blank": 0}
        or Counter(by["clarify"]) != Counter(by["reorder"])
    ):
        raise ValueError("unmatched prefix controls")


def capture(model, root, binary):
    if model["arm"] != "mix":
        raise ValueError("expected the original mixed run")
    return capture_checkpoint(model, root, binary, x.recipe("mix"))


def capture_checkpoint(model, root, binary, settings):
    m = model["meta"]
    path = root / (x.base.jobs.recipe_stem(settings) + ".nvt")
    if (
        list(map(str, settings)) != m["settings"]
        or engines.digest(binary) != m["engine_sha256"]
        or engines.digest(path) != m["sha256"]
        or engines.digest(root / "train.tsv") != m["training_sha256"]
        or engines.digest(root / "words.txt") != m["lexicon_sha256"]
    ):
        raise ValueError("expected the original graph, corpus and runtime")
    panel = ref.items()
    vocab = inventory(binary, root, panel)
    check(vocab, panel)
    cmd = ["--device", "0", "history"]
    result = paths.replay(
        [binary, *cmd, path], requests(panel), lambda lines: lines.read().encode("ascii")
    )
    return dict(result, engine=m["engine_sha256"], model=m["sha256"], vocab=vocab, cmd=cmd)


def reply(q, line, expected, ports):
    record = engines.decode(q, line)
    ids = record["ids"]
    stop = record["stop"]
    if (
        record["prompt_tokens"] != expected
        or not 1 <= len(ids) <= q.limit
        or not all(2 <= i < len(ports) for i in ids[:-1])
        or not 0 <= ids[-1] < len(ports)
        or stop == "stop"
        and ids[-1] != 1
        or stop == "length"
        and (len(ids) != q.limit or ids[-1] < 2)
        or stop == "invalid"
        and ids[-1] != 0
        and "raw_hex" not in record
    ):
        raise ValueError("invalid answer trajectory")
    raw = bytes.fromhex("".join(ports[i] for i in ids))
    if raw.hex() != line.split("\t")[3]:
        raise ValueError("tokens do not match output bytes")
    if stop == "invalid" and ids[-1] != 0:
        try:
            raw.decode("utf-8")
        except UnicodeDecodeError:
            pass
        else:
            raise ValueError("unexpected invalid answer")
    return record


def parse(data, panel):
    check(data["vocab"], panel)
    if (
        data["cmd"] != ["--device", "0", "history"]
        or data["inputs"] != x.p.sha(requests(panel))
        or min(data["costs"][k] for k in ("elapsed_s", "cpu_s", "peak_rss_kib")) <= 0
    ):
        raise ValueError("wrong intervention settings")
    lines = iter(base64.b64decode(data["records"], validate=True).decode("ascii").splitlines())
    codes = data["vocab"]["codes"][len(PREFIXES) :]
    for label, mode, n, _ in plan():
        header = list(map(int, next(lines).split("\t")))
        if header != [n, 0 if mode == "reset" else 2 * n, len(panel)]:
            raise ValueError(f"unmatched intervention timing {label} {mode} {header}")
        rows = [
            reply(q, next(lines), len(c) + 1, data["vocab"]["ports"])
            for q, c in zip(panel, codes, strict=True)
        ]
        yield (label, mode, n), rows
    if next(lines, None) is not None:
        raise ValueError("trailing model responses")


def describe(model, addon, data):
    if model["arm"] != "mix" or any(
        o["sha256"] != data["model"] or o["engine_sha256"] != data["engine"]
        for o in [model["final"], addon["mix"]]
    ):
        raise ValueError("wrong checkpoint or runtime")
    x.verify(model)
    panel = ref.items()
    by = {v["key"]: v for v in model["final"]["records"]}
    original = [by[q.key] for q in panel]
    changed = addon["mix"]["records"]
    ref.measure(changed, questions=clarify.items())
    _, base = ref.measure(original)
    print("prefix mode length strict groups name op number repeated lost gained unchanged")
    scores = {}
    for key, rows in parse(data, panel):
        c, flags = ref.measure(rows)
        same = sum(o["ids"] == v["ids"] for o, v in zip(original, rows, strict=True))
        if key[0] in ("baseline", "reset") and rows != original:
            raise ValueError("independent question replay changed")
        if key[:2] == ("clarify", "intact") and any(
            o["ids"] != v["ids"] or o["prompt_tokens"] != v["prompt_tokens"] + 24
            for o, v in zip(changed, rows, strict=True)
        ):
            raise ValueError("clarification replay changed")
        lost = sum(a and not b for a, b in zip(base, flags, strict=True))
        print(
            *key,
            *(c[s] for s in ("strict", "strict_pairs", "name", "op", "number", "double")),
            lost,
            c["strict"] - sum(base) + lost,
            same,
        )
        scores[key] = c
    print("costs", data["costs"])
    return scores


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mix", type=Path)
    cli.add_argument("clarified", type=Path)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    args = cli.parse_args()
    model = x.r.read(args.mix)
    if args.root:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a new archive")
        x.r.write(args.archive, capture(model, args.root, args.binary))
    describe(model, x.r.read(args.clarified), x.r.read(args.archive))
