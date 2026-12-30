"""Audit the local Qwen reference and NERVA on the same 24 identifier reversals."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import dialog_identifier_compound as x

PANEL = "3b253b6afaf0b2339bd2851f031f31d9ffc68d23090dd4553b2f7b33d177e9b3"
PROFILE = Path(__file__).resolve().parents[1] / "assistant" / "qwen-q4.json"
engines = x.base.engines


def items():
    panel = list(x.reference_items())
    if x.p.fingerprint(panel) != PANEL or len(panel) != 96 or {q.limit for q in panel} != {32}:
        raise ValueError("unexpected reference tasks")
    return panel


def audit(data, *, questions=None):
    # Bind the original local quantization, engine, and generation configuration.
    prior = json.loads(PROFILE.read_text(encoding="utf-8"))
    options = list(data["options"])
    i = options.index("--port") + 1
    if not 1024 <= int(options[i]) <= 65535:
        raise ValueError("unexpected reference port")
    options[i] = prior["options"][i]
    if (
        data["panel"] != (PANEL if questions is None else x.p.fingerprint(questions))
        or data["sha256"] != engines.SHA
        or data["model"] != engines.GGUF
        or any(data[k] != prior[k] for k in ("engine_sha256", "bytes"))
        or options != prior["options"]
        or not 0 < data["ready_s"] < data["elapsed_s"]
        or min(data["peak_rss_kib"], data["cpu_s"]) <= 0
    ):
        raise ValueError("reference configuration changed")
    return measure(data["records"], questions=questions)


def measure(rows, *, questions=None):
    panel = items() if questions is None else questions
    if len(panel) != 96:
        raise ValueError("expected exactly 24 reversal groups")
    counts, hits = x.score(panel, rows)
    for q, r in zip(panel, rows, strict=True):
        t = r["text"].strip()
        assign = f"{q.name} {q.op}= {q.n}"
        if q.op in ("+", "-") and r["stop"] == "stop" and t in (assign, "`" + assign + "`"):
            counts["augmented"] += 1
        counts["hits_" + q.op] += x.p.grade(q, r)["correct"]
    inclusive = [
        ok or bool(x.p.grade(q, y)["format_only"])
        for q, y, ok in zip(panel, rows, hits, strict=True)
    ]
    for kind, flags in (("strict", hits), ("markdown_allowed", inclusive)):
        counts[kind] = sum(flags)
        counts[kind + "_terminal"] = sum(v for j, v in enumerate(flags) if j % 4 < 2)
        counts[kind + "_late"] = sum(v for j, v in enumerate(flags) if j % 4 >= 2)
        counts[kind + "_pairs"] = sum(all(flags[j : j + 4]) for j in range(0, len(flags), 4))
    return counts, hits


def student(data):
    if data["arm"] != "mix":
        raise ValueError("require the prespecified mix run")
    x.verify(data)
    by_key = {row["key"]: row for row in data["final"]["records"]}
    return measure([by_key[q.key] for q in items()])


def compare(reference, model=None):
    counts, ref = audit(reference)
    print("qwen", dict(counts))
    print(
        "reference s cpu_s peak_kib",
        *(reference[k] for k in ("elapsed_s", "cpu_s", "peak_rss_kib")),
    )
    if model is not None:
        c, hits = student(model)
        print("mix", dict(c))
        print("nerva-only", sum(a and not b for a, b in zip(hits, ref, strict=True)))
        print("qwen-only", sum(b and not a for a, b in zip(hits, ref, strict=True)))


def run(root, port):
    if not 1024 <= port <= 65535:
        raise ValueError("invalid server port")
    result = engines.reference(SimpleNamespace(root=root, port=port), items())
    result["panel"] = PANEL
    audit(result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--mix", type=Path)
    cli.add_argument(
        "--local", type=Path, help="Directory containing the pinned GGUF and CPU runtime"
    )
    cli.add_argument("--port", default=18973, type=int)
    args = cli.parse_args()
    if args.local:
        if args.archive.exists():
            cli.error("use a new archive for a local run")
        x.r.write(args.archive, run(args.local, args.port))
    compare(x.r.read(args.archive), x.r.read(args.mix) if args.mix else None)
