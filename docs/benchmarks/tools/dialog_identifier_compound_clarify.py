"""Follow-up diagnostic with an explicit ban on assignments in both frozen models."""

import argparse
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import dialog_identifier_compound_reference as ref

x, engines = ref.x, ref.engines
PANEL = "86bf3dc8300adf348bf5125def0179d759a55c14afdba27cdfc54161a8d4659f"
PREFIX = "Ohne Zuweisung und ohne Markdown. "


def items():
    rows = [replace(q, prompt=PREFIX + q.prompt) for q in ref.items()]
    if x.p.fingerprint(rows) != PANEL:
        raise ValueError("changed clarification")
    return rows


def capture(model, root, binary, local, port):
    if model["arm"] != "mix":
        raise ValueError("need the original mix run")
    path = root / (x.base.jobs.recipe_stem(x.recipe("mix")) + ".nvt")
    verify_files = model["meta"]
    if (
        engines.digest(binary) != verify_files["engine_sha256"]
        or engines.digest(path) != verify_files["sha256"]
    ):
        raise ValueError("different student graph or runtime")
    req = items()
    direct = engines.direct(
        SimpleNamespace(
            checkpoint=path, binary=binary, device=0, plain=False, label="compound-mix"
        ),
        req,
    )
    reference = engines.reference(SimpleNamespace(root=local, port=port), req)
    reference["panel"] = PANEL
    return {"mix": direct, "qwen": reference}


def describe(original, baseline, changed):
    questions = items()
    data = changed["mix"]
    if (
        any(
            data[k] != baseline["final"][k]
            for k in ("engine_sha256", "sha256", "bytes", "options", "model")
        )
        or min(data[k] for k in ("elapsed_s", "cpu_s", "peak_rss_kib")) <= 0
    ):
        raise ValueError("mismatched NERVA checkpoint or mode")
    runs = {
        "mix": (ref.student(baseline), ref.measure(data["records"], questions=questions)),
        "qwen": (ref.audit(original), ref.audit(changed["qwen"], questions=questions)),
    }
    for model, (before, after) in runs.items():
        print(model, "original", dict(before[0]))
        print(model, "clarified", dict(after[0]))
        print(
            model,
            "lost",
            sum(a and not b for a, b in zip(before[1], after[1], strict=True)),
            "gained",
            sum(b and not a for a, b in zip(before[1], after[1], strict=True)),
        )
        print(
            model,
            "s cpu_s peak_kib",
            *(changed[model][k] for k in ("elapsed_s", "cpu_s", "peak_rss_kib")),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("original", type=Path)
    cli.add_argument("mix", type=Path)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--local", type=Path)
    cli.add_argument("--port", default=18973, type=int)
    args = cli.parse_args()
    base = x.r.read(args.mix)
    if args.local:
        if not (args.binary and args.root) or args.archive.exists():
            cli.error("specify --binary, --root and a new archive")
        x.r.write(args.archive, capture(base, args.root, args.binary, args.local, args.port))
    describe(x.r.read(args.original), base, x.r.read(args.archive))
