"""Separate a useful preference change from a correct free reply in a joint graph."""

import argparse
import math
import struct
from collections import Counter
from pathlib import Path
from statistics import median

import dialog_assistant_choice as choice
import dialog_assistant_practice as trainer
import dialog_contrast as contrast
import dialog_word_order_paths as paths

b, t = trainer.b, trainer.t
FMT = struct.Struct("<HHffd")
MODES = ("intact", "cells", "traces", "empty")
PANELS = ("seen", "pair", "phrase", "new")
EPS = 1e-5


def questions(sections):
    by_key = []
    for name in PANELS:
        rows = [q for q in sections[name] if q.task != "read"]
        if len(rows) != (288 if name == "new" else 768):
            raise ValueError("unexpected number of questions")
        for i in range(0, len(rows), 2):
            q, p = rows[i : i + 2]
            if (
                q.task != p.task
                or q.answer == p.answer
                or q.prompt == p.prompt
                or not q.key.endswith("-0")
                or p.key != q.key[:-1] + "1"
            ):
                raise ValueError("not a matched change of instruction")
            by_key.append((name, q, p))
    return by_key


def stm(mode, pairs):
    return "".join(
        "\t".join((mode, q.prompt.encode().hex(), q.answer.encode().hex(), p.answer.encode().hex()))
        + "\n"
        for _, first, second in pairs
        for q, p in ((first, second), (second, first))
    )


def fork(a, c):
    for i, (l, r) in enumerate(zip([*a, 1], [*c, 1], strict=False)):
        if l != r:
            return a[:i], l, r
    raise ValueError("no point of divergence")


def check_words(ids, words, ports):
    if set(ids) != set(words):
        raise ValueError("different stimulus list")
    for word, seq in ids.items():
        if (
            any(type(i) is not int or i < 2 or i >= len(ports) for i in seq)
            or b"".join(ports[i].text for i in seq) != word.encode()
        ):
            raise ValueError("invalid input or output encoding")


def queries(pairs):
    return sorted({text for _, q, p in pairs for text in (q.prompt, p.prompt, q.answer, p.answer)})


def pack(lines, pairs, idx):
    values = bytearray()
    for _, q, p in pairs:
        for case, other in ((q, p), (p, q)):
            ids, prefix, x, y, top, rank, v, w, z = next(lines).rstrip("\n").split("\t")
            if contrast.ids(ids) != idx[case.prompt] or (
                contrast.ids(prefix),
                int(x),
                int(y),
            ) != fork(idx[case.answer], idx[other.answer]):
                raise ValueError("changed request or forced answer prefix")
            values.extend(FMT.pack(int(top), int(rank), float(v), float(w), float(z)))
    if next(lines, None) is not None:
        raise ValueError("excess decisions")
    return bytes(values)


def capture(record, sections, root, binary):
    meta = record["meta"]
    net = root / (trainer.training.recipe_stem(meta["settings"]) + ".nvt")
    digest = b.engines.digest
    if (digest(net), digest(binary), digest(root / "train.tsv")) != tuple(
        meta[k] for k in ("sha256", "engine_sha256", "training_sha256")
    ):
        raise ValueError("weights, engine or vocabulary source do not match")
    pairs = questions(sections)
    ports, idx = trainer.lex.coverage.read(
        binary, root / "train.tsv", trainer.lex.STANDARD, queries(pairs)
    )
    if ports != trainer.expected_ports():
        raise ValueError("changed ports")
    trials = {}
    for m in MODES:
        obs = paths.replay(
            [binary, "--device", "0", "probe", net],
            stm(m, pairs),
            lambda lines: pack(lines, pairs, idx),
        )
        print("probe", m, obs["costs"], flush=True)
        trials[m] = obs
    return {
        "arm": record["arm"],
        "model": digest(net),
        "engine": digest(binary),
        "device": 0,
        "sequences": idx,
        "trials": trials,
    }


def decision(prefix, a, c, rows, free, size, mode):
    if mode == "empty" and (
        rows[0][0] != rows[1][0] or rows[0][2:] != (rows[1][3], rows[1][2], rows[1][4])
    ):
        raise ValueError("input survived full reset")
    reached = True
    for (top, rank, v, w, z), expected, rival, reply in zip(
        rows, (a, c), (c, a), free, strict=True
    ):
        if not (
            0 <= top < size
            and 1 <= rank <= size
            and all(map(math.isfinite, (v, w, z)))
            and z + 1e-5 >= max(v, w)
            and (top != expected or (rank == 1 and v >= w))
            and (rank != 1 or v >= w)
            and (top != rival or w >= v)
        ):
            raise ValueError("invalid neuron scores")
        ids = reply["ids"]
        if len(ids) <= len(prefix) or ids[: len(prefix)] != prefix:
            reached = False
        elif mode == "intact" and ids[len(prefix)] != top:
            raise ValueError("intact probe disagrees with free generation")
    (u, v) = tuple(float(q[2]) - float(q[3]) for q in rows)
    d = u + v
    better = min(u, v) > EPS
    both = (rows[0][0], rows[1][0]) == (a, c)
    return Counter(
        n=1,
        positive=d > EPS,
        direction=better,
        both=both,
        reachable=reached,
        free=both and reached,
        unbalanced=d > EPS and not better,
        outsider=better and not both,
        forced=bool(prefix),
    ), d


def study(data, record, sections):
    meta = record["meta"]
    if (data["arm"], data["model"], data["engine"], data["device"], tuple(data["trials"])) != (
        record["arm"],
        meta["sha256"],
        meta["engine_sha256"],
        0,
        MODES,
    ):
        raise ValueError("wrong intervention or model")
    idx = data["sequences"]
    ports = trainer.expected_ports()
    pairs = questions(sections)
    check_words(idx, queries(pairs), ports)
    replies = {y["key"]: y for k in PANELS for y in record["stages"][-1]["answers"][k]}
    out = {}
    intact = {}
    for m in MODES:
        runs = paths.unpack(data["trials"][m], FMT, stm(m, pairs))
        for name, q, p in pairs:
            prefix, a, c = fork(idx[q.answer], idx[p.answer])
            rows = (next(runs), next(runs))
            free = (replies[q.key], replies[p.key])
            hit, d = decision(prefix, a, c, rows, free, len(ports), m)
            if m == "intact":
                intact[q.key] = hit["both"]
                if choice.classify(q, p, *free) in ("left", "right"):
                    hit.update(unchanged=1, helpful=d > EPS, substantial=d > 1)
            else:
                hit.update(
                    lost=intact[q.key] and not hit["both"], gained=not intact[q.key] and hit["both"]
                )
            tot, values = out.setdefault((name, q.task, m), (Counter(), []))
            tot.update(hit)
            values.append(d)
        if next(runs, None) is not None:
            raise ValueError("extra intervention")
    return out


def report(data, record, sections):
    scores = study(data, record, sections)
    for (name, k, mode), (a, series) in scores.items():
        if mode == "intact":
            print(
                name,
                k,
                *(
                    a[n]
                    for n in (
                        "n",
                        "forced",
                        "positive",
                        "unbalanced",
                        "direction",
                        "outsider",
                        "both",
                        "reachable",
                        "free",
                    )
                ),
                "removed traces, cells, both",
                *[scores[name, k, m][0]["both"] for m in MODES[1:]],
                "median",
                round(median(series), 4),
            )
            if name == "pair":
                print("same choice", k, a["unchanged"], a["helpful"], a["substantial"])
    for name in PANELS:
        for mode in MODES:
            subset = [c for (p, _, m), (c, _) in scores.items() if p == name and m == mode]
            total = sum(subset, Counter())
            print(
                "intact vs intervention",
                name,
                mode,
                *(total[k] for k in ("both", "lost", "gained")),
            )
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
    sections = trainer.profiles(args.data)
    if args.graphs:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh archive")
        b.save(args.archive, capture(record, sections, args.graphs, args.binary))
    report(b.read(args.archive), record, sections)
