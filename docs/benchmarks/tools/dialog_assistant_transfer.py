"""Grade independent responses. The assistant sees only UTF-8 prompts, never the task or target."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import assistant_run as engines
import dialog_assistant_examples as t
import dialog_assistant_reading as reading
import dialog_programs as programs
from german_reading import sha

PROFILE = Path(__file__).resolve().parents[1] / "assistant" / "qwen-q4.json"
SECTIONS = (*t.HELD, "new", "read")


def panels(root):
    all_cases = t.panel()
    if t.digest(all_cases) != "156c83eb234af4ce9346e3ffb71b597fa29d191aac551180a0962245fd0ee3fc":
        raise ValueError("unexpected synthetic panel")
    return {
        "pair": all_cases[:768],
        "phrase": all_cases[768:1536],
        "new": all_cases[1536:],
        "read": reading.inventory(root)[1],
    }


def unique(pairs):
    if len(pairs) != len(dict(pairs)):
        raise ValueError("duplicate key")
    return dict(pairs)


def json_match(text, answer):
    # Compare canonical forms so true, 1, 1.0 and "1" are not interchangeable.
    try:
        actual = json.loads(text, object_pairs_hook=unique)
        return json.dumps(actual, sort_keys=True, allow_nan=False) == json.dumps(
            json.loads(answer), sort_keys=True
        )
    except (ValueError, RecursionError):
        return False


def correct(item, text, stop):
    if stop != "stop":
        return False
    if item.task == "json":
        return json_match(text, item.answer)
    if item.task in ("expression", "identifier"):
        expected = programs.parts(item.answer)
        return expected is not None and programs.parts(text) == expected
    return text.strip() == item.answer


def record_keys(rows):
    for row in rows:
        row["prompt_sha256"] = sha(row.pop("prompt"))
    return rows


def flags(items, rows):
    result = []
    for item, y in zip(items, rows, strict=True):
        if (
            item.key != y["key"]
            or y["prompt_sha256"] != sha(item.prompt)
            or not 1 <= y["tokens"] <= item.limit
            or y["prompt_tokens"] < 1
            or not isinstance(y["text"], str)
            or y["stop"] not in ("stop", "length", "invalid")
        ):
            raise ValueError("wrong prompt, answer length or termination")
        result.append(correct(item, y["text"], y["stop"]))
    return result


def detail(items, rows):
    hits = flags(items, rows)
    counts = {}
    for task in dict.fromkeys(q.task for q in items):
        sub = [(q, y, ok) for q, y, ok in zip(items, rows, hits, strict=True) if q.task == task]
        values = [ok for _, _, ok in sub]
        c = Counter(total=len(sub), right=sum(values))
        if task != "read":
            if len(sub) % 4 or any(
                len({q.key.rsplit("-", 2)[0] for q, _, _ in sub[i : i + 4]}) != 1
                for i in range(0, len(sub), 4)
            ):
                raise ValueError("incomplete quartet")
            c["groups"] = sum(all(values[i : i + 4]) for i in range(0, len(sub), 4))
        for q, y, ok in sub:
            c[y["stop"]] += 1
            if task == "evidence":
                c["absent" if q.answer == "unbekannt" else "known"] += int(ok)
            if task in ("identifier", "expression"):
                parsed = programs.parts(y["text"]) if y["stop"] == "stop" else None
                if parsed:
                    for part, a, b in zip(
                        ("name", "op", "digit"), parsed, programs.parts(q.answer), strict=True
                    ):
                        c[part] += int(a == b)
            if task == "read":
                c["contained"] += int(
                    y["stop"] == "stop"
                    and bool(y["text"].strip())
                    and y["text"].strip() in q.prompt.split("\n")[0]
                )
        counts[task] = c
    return counts


def report(label, data, root, *, verbose=False):
    sections = panels(root)
    if list(data) != list(sections):
        raise ValueError("missing or reordered section")
    counts = {}
    for k, items in sections.items():
        counts[k] = detail(items, data[k])
        totals = sum(counts[k].values(), Counter())
        print(label, k, *(totals[i] for i in ("right", "total", "groups", "length", "invalid")))
        if verbose:
            for task, c in counts[k].items():
                print(task, dict(c))
    a, b = (flags(sections[k], data[k]) for k in t.HELD)
    both = [i and j for i, j in zip(a, b, strict=True)]
    print(label, "both", sum(both), "eight", sum(all(both[i : i + 4]) for i in range(0, len(a), 4)))
    return counts


def save(path, data):
    with path.open("xb") as f:
        f.write(
            gzip.compress(
                json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode(), mtime=0
            )
        )


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def audit_ref(record, items):
    prior = json.loads(PROFILE.read_text(encoding="utf-8"))
    options = list(record["options"])
    i = options.index("--port") + 1
    if not 1024 <= int(options[i]) <= 65535:
        raise ValueError("reference port")
    options[i] = prior["options"][i]
    if (
        record["sha256"] != engines.SHA
        or record["model"] != engines.GGUF
        or any(record[k] != prior[k] for k in ("engine_sha256", "bytes"))
        or options != prior["options"]
        or not 0 < record["ready_s"] < record["elapsed_s"]
        or min(record["peak_rss_kib"], record["cpu_s"]) <= 0
        or record["panel"] != t.digest(items)
        or any(
            r["stop"] not in ("stop", "length") or r["elapsed_s"] <= 0 for r in record["records"]
        )
    ):
        raise ValueError("reference profile mismatch")
    flags(items, record["records"])


def reference(directory, root, model=None, port=18973):
    outputs = {}
    for section, items in panels(root).items():
        path = directory / f"qwen-{section}.json.gz"
        if model and not path.exists():
            directory.mkdir(exist_ok=True, parents=True)
            result = engines.reference(SimpleNamespace(root=model, port=port), items)
            result["panel"] = t.digest(items)
            record_keys(result["records"])
            audit_ref(result, items)
            save(path, result)
        result = read(path)
        audit_ref(result, items)
        outputs[section] = result["records"]
        print(
            section,
            "elapsed, cpu seconds, peak KiB",
            *(result[k] for k in ("elapsed_s", "cpu_s", "peak_rss_kib")),
            flush=True,
        )
    report("qwen", outputs, root, verbose=True)
    return outputs


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--reference", type=Path)
    cli.add_argument("--port", type=int, default=18973)
    args = cli.parse_args()
    if not 1024 <= args.port <= 65535:
        cli.error("invalid port")
    reference(args.directory, args.data, args.reference, args.port)
