"""Replace punctuation by equally long silent intervals on frozen direct graphs."""

import argparse
from collections import Counter
from dataclasses import replace
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import dialog_identifier_distance as d
import dialog_roles as r

# All conditions share the same prefix including the identifier.
SCHEDULE = {
    "none": ("", 0, 0),
    "period": (".", 0, 0),
    "space": (" ", 0, 0),
    "comma": (",", 0, 0),
    "question": ("?", 0, 0),
    "period-period": ("..", 0, 0),
    "before1": ("", 1, 0),
    "before2": ("", 2, 0),
    "before3": ("", 3, 0),
    "before4": ("", 4, 0),
    "after1": ("", 0, 1),
    "after2": ("", 0, 2),
    "after3": ("", 0, 3),
    "after4": ("", 0, 4),
    "period-before2": (".", 2, 0),
    "period-after2": (".", 0, 2),
}
ARMS = ("terminal", "late")


def questions(mode):
    suffix = SCHEDULE[mode][0]
    return [
        replace(x, prompt=x.prompt + suffix, key=mode + "-" + x.key)
        for x in (d.render(q, "terminal") for q in d.base.task.panel())
    ]


def observe(binary, root, refs, device):
    rows = []
    for arm, mode in product(ARMS, SCHEDULE):
        _suffix, before, after = SCHEDULE[mode]
        (path,) = (root / f"distance-{arm}-16464").glob("*.nvt")
        if d.base.engines.digest(path) != refs[arm]["sha256"]:
            raise ValueError("unexpected frozen graph")
        args = SimpleNamespace(
            binary=binary,
            device=device,
            label=arm + "-" + mode,
            checkpoint=path,
            plain=False,
            prompt_wait=before,
            response_wait=after,
        )
        rows.append(d.base.engines.direct(args, questions(mode)))
    return {"runs": rows, "engine": d.base.engines.digest(binary), "device": device}


def verify(refs, data):
    if data["device"] != 0:
        raise ValueError("the reference is on device 0")
    summary = {}
    for (arm, k), run in zip(product(ARMS, SCHEDULE), data["runs"], strict=True):
        source = refs[arm]
        if (
            source["distance"]["arm"] != arm
            or source["distance"].get("ticks", 2) != 2
            or source["distance"].get("wait", 0) != 0
            or source["distance"]["ports"] != d.lex.PORTS
        ):
            raise ValueError("wrong reference timing")
        suffix, before, after = SCHEDULE[k]
        options = ["--device", "0", "batch"]
        if before:
            options += ["--prompt-wait", str(before)]
        if after:
            options += ["--response-wait", str(after)]
        if (
            run["model"] != arm + "-" + k
            or run["options"] != options
            or run["engine_sha256"] != data["engine"]
            or run["sha256"] != source["sha256"]
        ):
            raise ValueError("wrong model or delay")
        if min(run[key] for key in ("cpu_s", "elapsed_s", "peak_rss_kib")) <= 0:
            raise ValueError("missing cost")
        ref = source["distance"]["test"]["records"]
        start = d.ARMS.index("terminal") * 512
        baseline = ref[start : start + 512]
        rows = run["records"]
        for out, z in zip(rows, baseline, strict=True):
            if out["prompt_tokens"] != z["prompt_tokens"] + len(suffix):
                raise ValueError("unexpected stimulus duration")
        if k in ("none", "period"):
            start = d.ARMS.index("terminal" if k == "none" else "late") * 512
            for new, old in zip(rows, ref[start : start + 512], strict=True):
                if any(old[key] != new[key] for key in ("prompt", "text", "stop", "tokens", "ids")):
                    raise ValueError("reference no longer reproduces")
        stats = Counter()
        hits = []
        for q, row, z in zip(questions(k), rows, baseline, strict=True):
            g = d.p.grade(q, row)
            stats.update(g)
            stats.update(same=row["ids"] == z["ids"])
            hits.append(g["correct"])
        stats.update(
            both=sum(a * b for a, b in zip(hits[::2], hits[1::2], strict=True)),
            ticks=2 * len(suffix) + before + after,
        )
        summary[arm, k] = stats
    return summary


def describe(refs, data):
    print("training intervention extra_ticks correct both name op number unchanged syntax limit")
    for (arm, k), s in verify(refs, data).items():
        print(
            arm,
            k,
            *(
                s[x]
                for x in (
                    "ticks",
                    "correct",
                    "both",
                    "name",
                    "op",
                    "number",
                    "same",
                    "parsed",
                    "length",
                )
            ),
        )
    print(
        "wall cpu KiB",
        *(round(sum(run[key] for run in data["runs"]), 3) for key in ("elapsed_s", "cpu_s")),
        max(run["peak_rss_kib"] for run in data["runs"]),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument(
        "--reference", type=Path, default=Path(__file__).resolve().parents[1] / "dialog-lexicon"
    )
    args = cli.parse_args()
    refs = {arm: r.read(args.reference / f"distance-{arm}-16464.json.gz") for arm in ARMS}
    if args.root:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a new archive")
        r.write(args.archive, observe(args.binary, args.root, refs, 0))
    describe(refs, r.read(args.archive))
