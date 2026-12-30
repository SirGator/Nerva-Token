"""Separate JSON structure, values and causal effects of the first bracket at token three."""

import argparse
import base64
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import dialog_assistant_timing_paths as check

b, steps, trainer = check.b, check.steps, check.trainer
SECTIONS = ("pair", "phrase")
ARMS = tuple(check.timing.CLOCKS)
NAME = {"[": 2, "{": 6}
NUMBER = {"[": 5, "{": 13}
LENGTH = {"[": 8, "{": 16}


def extract(text, kind):
    """Credit schema only for the requested container, names, number types and arity."""
    try:
        actual = json.loads(text, object_pairs_hook=b.unique)
    except (ValueError, RecursionError):
        return None
    if kind == "[" and isinstance(actual, list) and len(actual) == 2:
        name, number = actual
    elif kind == "{" and isinstance(actual, dict) and set(actual) == {"name", "nr"}:
        name, number = actual["name"], actual["nr"]
    else:
        return None
    if type(name) is not str or type(number) is not int:
        return None
    return name, number


def design():
    questions = [q for q in b.t.panel() if q.task == "json"]
    if len(questions) != 192:
        raise ValueError("unexpected number of JSON exercises")
    for section, rows in zip(SECTIONS, (questions[:96], questions[96:]), strict=True):
        for i, q in enumerate(rows):
            alt = rows[i ^ 1]
            kind = q.answer[0]
            other = alt.answer[0]
            expected = extract(q.answer, kind)
            if (
                f"-{section}-" not in q.key
                or q.key[:-1] != alt.key[:-1]
                or {kind, other} != {"[", "{"}
                or expected is None
                or expected != extract(alt.answer, other)
            ):
                raise ValueError("inconsistent alternative")
            yield section, q, replace(q, answer=alt.answer)


def requests(rows):
    return "".join(
        f"intact\t{case.prompt.encode().hex()}\t{case.answer.encode().hex()}\n"
        for _, q, alt in rows
        for case in (q, alt)
    )


def command(record):
    cmd = steps.CMD.copy()
    for flag, value in trainer.delays(record["meta"]["settings"]).items():
        cmd.extend(["--" + flag.replace("_", "-"), str(value)])
    return cmd


def capture(record, root, engine, rows):
    m = record["meta"]
    net = root / (trainer.training.recipe_stem(m["settings"]) + ".nvt")
    digest = b.engines.digest
    if (digest(net), digest(engine)) != (m["sha256"], m["engine_sha256"]):
        raise ValueError("wrong binary or trained graph")
    cmd = command(record)
    obs = steps.signal.paths.replay(
        [engine, *cmd[: len(steps.CMD)], net, *cmd[len(steps.CMD) :]],
        requests(rows),
        lambda lines: lines.read().encode("ascii"),
    )
    return dict(model=m["sha256"], engine=m["engine_sha256"], cmd=cmd, **obs)


def fields(q, anchor):
    kind = q.answer[0]
    name, num = extract(q.answer, kind)
    stop = anchor["stop"] == "stop"
    value = extract(anchor["text"], kind) if stop else None
    ok = b.correct(q, anchor["text"], anchor["stop"])
    if ok != (value == (name, num)):
        raise ValueError("different grading of a free answer")
    return Counter(
        n=1,
        stop=int(stop),
        shape=int(value is not None),
        name=int(value is not None and value[0] == name),
        number=int(value is not None and value[1] == num),
        right=int(ok),
    )


def positions(case, anchor, original, alternate, ports):
    a = case.answer[0]
    if (
        len(original) != LENGTH[a]
        or len(original) + len(alternate) != 24
        or original[0][0] == alternate[0][0]
        or original[1][0] != alternate[1][0]
        or original[2][0] == alternate[2][0]
        or original[0][1] != alternate[0][1]
        or ports[original[1][0]].text != b'"'
    ):
        raise ValueError("unexpected token layout or altered prompt")
    expected = extract(case.answer, a)
    if (
        ports[original[NAME[a]][0]].text != expected[0].encode()
        or ports[original[NUMBER[a]][0]].text != str(expected[1]).encode()
    ):
        raise ValueError("misplaced content")
    u, v = original[2][1], alternate[2][1]
    matches = u == original[2][0]
    reached = anchor["ids"][:2] == [x[0] for x in original[:2]]
    result = fields(case, anchor)
    result["reached"] = int(reached)
    result["switch"] = int(matches and v == alternate[2][0])
    result["changed"] = int(u != v)
    result["both_expected"] = int(matches and u == v)
    result["third"] = int(matches)
    result["third_reached"] = int(matches and reached)
    result["forced_name"] = int(original[NAME[a]][0] == original[NAME[a]][1])
    result["forced_number"] = int(original[NUMBER[a]][0] == original[NUMBER[a]][1])
    error = next((k for k, (t, top, *_) in enumerate(original) if t != top), len(original))
    result["error", error] += 1
    for i, (t, top, *_) in enumerate(original):
        result["position", i] += t == top
    return result


def decode(obs, model, rows, ports):
    m = model["meta"]
    if (
        obs["cmd"] != command(model)
        or obs["inputs"] != b.sha(requests(rows))
        or obs["model"] != m["sha256"]
        or obs["engine"] != m["engine_sha256"]
        or min(obs["costs"][k] for k in ("elapsed_s", "cpu_s", "peak_rss_kib")) <= 0
    ):
        raise ValueError("unmatched trajectory or timing")
    lines = iter(base64.b64decode(obs["records"], validate=True).decode("ascii").splitlines())
    final = model["stages"][-1]["answers"]
    free = {r["key"]: r for label in SECTIONS for r in final[label] if r["key"].startswith("json-")}
    if set(free) != {q.key for _, q, _ in rows}:
        raise ValueError("unmatched free answers")
    out = {(section, k): Counter() for section in SECTIONS for k in NAME}
    for section, q, alt in rows:
        n, original = steps.teacher.parse(next(lines))
        other, alternate = steps.teacher.parse(next(lines))
        anchor = free[q.key]
        if n != other:
            raise ValueError("different prompt lengths")
        steps.validate(n, original, q, ports, anchor)
        steps.validate(n, alternate, alt, ports)
        out[section, q.answer[0]].update(positions(q, anchor, original, alternate, ports))
    if next(lines, None) is not None or any(z["n"] != 48 for z in out.values()):
        raise ValueError("changed coverage")
    return out


def report(arm, obs, record, rows):
    stats = decode(obs, record, rows, trainer.expected_ports())
    for (panel, kind), z in stats.items():
        print(
            arm,
            panel,
            kind,
            *(
                z[k]
                for k in (
                    "stop",
                    "shape",
                    "name",
                    "number",
                    "right",
                    "reached",
                    "third_reached",
                    "third",
                    "changed",
                    "switch",
                    "both_expected",
                    "forced_name",
                    "forced_number",
                )
            ),
        )
        print("first error", *[z["error", i] for i in range(LENGTH[kind] + 1)])
        print("with prefix", *[z["position", i] for i in range(LENGTH[kind])])
    print("costs", arm, obs["costs"], flush=True)


def run(args):
    rows = list(design())
    for arm in ARMS:
        filename = f"{arm}-{trainer.SEED}"
        model = b.read(args.archive / (filename + ".json.gz"))
        check.verify_arm(model, arm)
        path = (args.root or args.archive) / ("json-signal-" + filename + ".json.gz")
        if args.root and not path.exists():
            if not args.binary:
                raise ValueError("original binary required")
            obs = capture(model, args.root / filename, args.binary, rows)
            decode(obs, model, rows, trainer.expected_ports())
            b.save(path, obs)
        report(arm, b.read(path), model, rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    run(cli.parse_args())
