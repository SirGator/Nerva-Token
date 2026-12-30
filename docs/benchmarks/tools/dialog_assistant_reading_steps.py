"""Locate failures on short German reading exercises before and after the first free error."""

import argparse
import base64
from collections import Counter
from pathlib import Path
from statistics import median

import dialog_assistant_signal as signal
import dialog_teacher as teacher

b, trainer = signal.b, signal.trainer
MODES = ("intact", "cells", "traces", "empty")
ARMS = ("all", "fixed", "oja", "structure")
CMD = ["--device", "0", "teacher"]


def request(parts):
    return "".join(
        f"{mode}\t{q.prompt.encode().hex()}\t{q.answer.encode().hex()}\n"
        for mode in MODES
        for rows in parts
        for q in rows
    )


def capture(model, engine, root, parts):
    m = model["meta"]
    net = root / (trainer.training.recipe_stem(m["settings"]) + ".nvt")
    digest = b.engines.digest
    if (digest(net), digest(engine), digest(root / "train.tsv")) != (
        m["sha256"],
        m["engine_sha256"],
        m["training_sha256"],
    ):
        raise ValueError("use the original frozen model and binary")
    cmd = [*CMD, net]
    for flag, value in trainer.delays(m["settings"]).items():
        cmd.extend(["--" + flag.replace("_", "-"), str(value)])
    obs = signal.paths.replay(
        [engine, *cmd], request(parts), lambda lines: lines.read().encode("ascii")
    )
    return dict(
        model=m["sha256"], engine=m["engine_sha256"], cmd=[*CMD, *cmd[len(CMD) + 1 :]], **obs
    )


def validate(n, row, q, ports, anchor=None):
    target = [x[0] for x in row]
    if (
        any(
            not (0 <= top < len(ports) and 1 <= rank <= len(ports) and 0 <= t < len(ports))
            for t, top, rank, *_ in row
        )
        or b"".join(ports[i].text for i in target) != q.answer.encode()
        or len(target) > q.limit
    ):
        raise ValueError("invalid answer ports or decoding")
    if anchor is not None:
        trainer.lex.verify_answer(anchor, ports, q.limit)
        if anchor["prompt_sha256"] != b.sha(q.prompt) or anchor["prompt_tokens"] != n:
            raise ValueError("changed request")
        # Confirm decisions through and including the first mismatch. After that
        # the teaching trajectory has a different history than free generation.
        for (t, top, *_), actual in zip(row, anchor["ids"], strict=False):
            if actual != top:
                raise ValueError("free winner differs despite identical prefix")
            if actual != t:
                break
    return (n, tuple(target))


def decode(obs, model, parts, ports):
    m = model["meta"]
    cmd = CMD.copy()
    for flag, value in trainer.delays(m["settings"]).items():
        cmd.extend(["--" + flag.replace("_", "-"), str(value)])
    if (
        obs["model"] != m["sha256"]
        or obs["engine"] != m["engine_sha256"]
        or obs["cmd"] != cmd
        or obs["inputs"] != b.sha(request(parts))
        or min(obs["costs"][k] for k in ("elapsed_s", "cpu_s", "peak_rss_kib")) <= 0
    ):
        raise ValueError("changed models, clock, questions or costs")
    lines = iter(base64.b64decode(obs["records"], validate=True).decode("ascii").splitlines())
    final = model["stages"][-1]["answers"]
    anchors = {
        y["key"]: y for k in ("seen", "read") for y in final[k] if y["key"].startswith("read-")
    }
    if len(anchors) != 128 or not anchors.keys() <= {q.key for part in parts for q in part}:
        raise ValueError("changed free anchors")
    layout = {}
    result = {}
    for mode in MODES:
        for label, qs in zip(("train", "dev"), parts, strict=True):
            rows = []
            for q in qs:
                n, row = teacher.parse(next(lines))
                spec = validate(n, row, q, ports, anchors.get(q.key) if mode == "intact" else None)
                if spec != layout.setdefault(q.key, spec):
                    raise ValueError("changed teacher stimulus")
                rows.append(row)
            result[label, mode] = rows
    if next(lines, None) is not None or len(layout) != 320:
        raise ValueError("incomplete or extended panel")
    return result, layout


def metrics(rows, ports):
    body = [x for row in rows for x in row[:-1]]
    more = [x for row in rows for x in row[1:-1]]
    first = [row[0] for row in rows]
    stops = [row[-1] for row in rows]
    c = Counter()
    for name, group in (("body", body), ("first", first), ("more", more), ("stop", stops)):
        c[name] = sum(x[0] == x[1] for x in group)
        c[name + "_n"] = len(group)
        c[name + "_loss"] = sum(x[3] for x in group) / len(group) if group else 0
    c["rank"] = median(x[2] for x in first)
    for row in rows:
        c["covered"] += all(ports[x[0]].answer > 0 for x in row[:-1])
        c["same"] += all(x[0] == x[1] for x in row)
        c["second"] += row[0][2] == 2
        c["top10"] += row[0][2] <= 10
        c["winner"] += any(x[0] == x[1] for x in row[:-1])
    return c


def numbers(arm, study, parts, ports):
    for part, qs in zip(("train", "dev"), parts, strict=True):
        pairs = list(zip(qs, study[part, "intact"], strict=True))
        for digits in (True, False):
            rows = [
                row for q, row in pairs if (q.answer.isascii() and q.answer.isdigit()) == digits
            ]
            if not rows:
                continue
            z = metrics(rows, ports)
            print(
                arm,
                part,
                "digits" if digits else "rest",
                *[z[k] for k in ("first", "first_n", "more", "more_n", "stop")],
                "one target/choice",
                sum(ports[row[0][0]].text == b"1" for row in rows),
                sum(ports[row[0][1]].text == b"1" for row in rows),
            )


def show(arm, study, ports):
    for (part, mode), rows in study.items():
        v = metrics(rows, ports)
        print(
            arm,
            part,
            mode,
            *[
                v[k]
                for k in (
                    "covered",
                    "same",
                    "first",
                    "first_n",
                    "top10",
                    "rank",
                    "more",
                    "more_n",
                    "stop",
                    "winner",
                )
            ],
            *[round(v[k + "_loss"], 4) for k in ("first", "more", "stop")],
        )
        if mode != "intact":
            pairs = list(zip(study[part, "intact"], rows, strict=True))
            before = [a[0][0] == a[0][1] for a, _ in pairs]
            after = [a[0][0] == a[0][1] for _, a in pairs]
            print(
                "change",
                sum(x and not y for x, y in zip(before, after, strict=True)),
                sum(y and not x for x, y in zip(before, after, strict=True)),
                sum(a[0][1] != z[0][1] for a, z in pairs),
            )


def run(args):
    parts = b.reading.inventory(args.data)
    ports = trainer.expected_ports()
    known = None
    for arm in ARMS:
        filename = f"{arm}-{trainer.SEED}"
        model = b.read(args.archive / (filename + ".json.gz"))
        path = (args.root or args.archive) / ("reading-steps-" + filename + ".json.gz")
        if args.root and not path.exists():
            if not args.binary:
                raise ValueError("original binary required")
            obs = capture(model, args.binary, args.root / filename, parts)
            decode(obs, model, parts, ports)
            b.save(path, obs)
        obs = b.read(path)
        result, layout = decode(obs, model, parts, ports)
        if known is not None and layout != known:
            raise ValueError("different ports")
        known = layout
        show(arm, result, ports)
        numbers(arm, result, parts, ports)
        print("costs", arm, obs["costs"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    run(cli.parse_args())
