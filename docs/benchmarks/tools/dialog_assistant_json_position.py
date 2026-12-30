"""Move a JSON instruction before or after a fixed body, checking the exact token permutation."""

import argparse
from collections import Counter
from dataclasses import replace
from itertools import product
from pathlib import Path

import dialog_assistant_json_signal as j

b, trainer, t = j.b, j.trainer, j.b.t
TASKS = ("short", "create", "need")
ASKS = (
    "Nur JSON.",
    "Bitte nur JSON.",
    "Bitte nur gültiges JSON.",
    "Gib nur JSON zurück.",
    "Antworte ausschließlich mit JSON.",
)
SIDES = ("before", "after")


def body(task, q):
    kind = q.answer[0]
    form = "Array aus Name und Zahl" if kind == "[" else 'Objekt mit "name" und "nr"'
    name, n = j.extract(q.answer, kind)
    return {
        "short": f"{form} für {name} und {n}.",
        "create": f"Erstelle ein {form} für {name} mit der Nummer {n}.",
        "need": f"Ich brauche für {name} mit der Nummer {n} ein {form}.",
    }[task]


def design():
    cases = [q for panel, q, _ in j.design() if panel == "pair"]
    result = {"control": cases}
    for task in TASKS:
        centered = [replace(q, prompt=body(task, q)) for q in cases]
        result[task] = centered
        for n, ask in enumerate(ASKS):
            key = f"{task}-{n}"
            result[key + "-before"] = [replace(q, prompt=ask + " " + q.prompt) for q in centered]
            result[key + "-after"] = [replace(q, prompt=q.prompt + " " + ask) for q in centered]
    example = [(q.prompt, q.answer) for panel, q, _ in j.design() if panel == "phrase"]
    if (
        [(q.prompt, q.answer) for q in result["need-2-after"]] != example
        or any(len({q.prompt for q in r}) != 96 for r in result.values())
        or {q.prompt for q in t.training()} & {q.prompt for r in result.values() for q in r}
    ):
        raise ValueError("unmatched or repeated material")
    return result


def texts(panels):
    return {q.prompt for r in panels.values() for q in r} | set(ASKS) | {" "}


def verify_inputs(index, panels, ports):
    j.steps.signal.check_words(index, texts(panels), ports)
    for task, n in product(TASKS, range(len(ASKS))):
        pref, suf = (panels[f"{task}-{n}-{side}"] for side in SIDES)
        for q, a, z in zip(panels[task], pref, suf, strict=True):
            left = index[ASKS[n]]
            right = index[q.prompt]
            if (
                index[a.prompt] != left + index[" "] + right
                or index[z.prompt] != right + index[" "] + left
            ):
                raise ValueError("changed tokens at sentence boundary")


def record(index, model, root, engine, panels):
    m = model["meta"]
    net = root / (trainer.training.recipe_stem(m["settings"]) + ".nvt")
    digest = b.engines.digest
    if (digest(root / "train.tsv"), digest(net), digest(engine)) != (
        m["training_sha256"],
        m["sha256"],
        m["engine_sha256"],
    ):
        raise ValueError("changed runtime or training")
    if index is None:
        ports, index = trainer.lex.coverage.read(
            engine, root / "train.tsv", trainer.lex.STANDARD, sorted(texts(panels))
        )
        if ports != trainer.expected_ports():
            raise ValueError("different port map")
        verify_inputs(index, panels, ports)
    answers = trainer.assay(net, panels, engine, "json-position", settings=m["settings"])
    return index, answers


def check_answers(answers, panels, index, model):
    ports = trainer.expected_ports()
    m = model["meta"]
    verify_inputs(index, panels, ports)
    expected = ["--device", "0", "batch"]
    for flag, val in trainer.delays(m["settings"]).items():
        expected.extend(["--" + flag.replace("_", "-"), str(val)])
    if (
        answers["engine_sha256"] != m["engine_sha256"]
        or answers["sha256"] != m["sha256"]
        or answers["bytes"] != m["bytes"]
        or answers["options"] != expected
        or set(answers["answers"]) != set(panels)
        or min(answers[k] for k in ("elapsed_s", "cpu_s", "peak_rss_kib")) <= 0
    ):
        raise ValueError("unmatched runtime")
    known = {
        q["prompt_sha256"]: q["ids"]
        for key in j.SECTIONS
        for q in model["stages"][-1]["answers"][key]
        if q["key"].startswith("json-")
    }
    if len(known) != 192:
        raise ValueError("missing anchors")
    verified = set()
    for k, qs in panels.items():
        obs = answers["answers"][k]
        b.flags(qs, obs)
        for q, r in zip(qs, obs, strict=True):
            trainer.lex.verify_answer(r, ports, q.limit)
            if r["prompt_tokens"] != len(index[q.prompt]) + 1:
                raise ValueError("input length mismatch")
            key = r["prompt_sha256"]
            if key in known:
                if r["ids"] != known[key]:
                    raise ValueError("different free response to original prompt")
                verified.add(key)
    if verified != set(known):
        raise ValueError("missed free response anchor")


def tally(rows, obs):
    if len(rows) % 2:
        raise ValueError("unmatched format choice")
    prev = exact = False
    z = Counter()
    for i, (q, r) in enumerate(zip(rows, obs, strict=True)):
        kind = q.answer[0]
        u = r["text"][:1]
        z.update(j.fields(q, r))
        z["bracket"] += u == kind
        z["wrong"] += u == ("[" if kind == "{" else "{")
        if i % 2:
            z["both"] += u == kind and prev
            z["both_exact"] += j.b.correct(q, r["text"], r["stop"]) and exact
        else:
            prev = u == kind
            exact = j.b.correct(q, r["text"], r["stop"])
    return z


def report(label, result, panels, index, model):
    check_answers(result, panels, index, model)
    stats = {}
    for k, qs in panels.items():
        z = tally(qs, result["answers"][k])
        print(
            label,
            k,
            *[
                z[name]
                for name in (
                    "bracket",
                    "wrong",
                    "both",
                    "shape",
                    "name",
                    "number",
                    "right",
                    "both_exact",
                    "stop",
                )
            ],
        )
        stats[k] = z
    print(
        label,
        "gain in both brackets",
        stats["need-2-before"]["both"] - stats["need-2-after"]["both"],
    )
    print(label, "cost", *[result[k] for k in ("elapsed_s", "cpu_s", "peak_rss_kib")], flush=True)


def run(args):
    panels = design()
    source = args.root or args.archive
    index_file = source / "json-position-tokens.json.gz"
    index = b.read(index_file) if index_file.exists() else None
    for arm in j.ARMS:
        filename = f"{arm}-{trainer.SEED}"
        model = b.read(args.archive / (filename + ".json.gz"))
        j.check.verify_arm(model, arm)
        path = source / ("json-position-" + filename + ".json.gz")
        if args.root and not path.exists():
            if not args.binary:
                raise ValueError("original binary required")
            index, obs = record(index, model, args.root / filename, args.binary, panels)
            check_answers(obs, panels, index, model)
            if not index_file.exists():
                b.save(index_file, index)
            b.save(path, obs)
        report(arm, b.read(path), panels, index, model)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    run(cli.parse_args())
