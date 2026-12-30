"""Measure free answers with fast writing reduced from the very first input."""

import argparse
from collections import Counter
from pathlib import Path

import dialog_assistant_joint as joint

trainer, b, t = joint.trainer, joint.b, joint.t
SCALES = ("0.65", "0.325", "0")


def capture(record, sections, root, binary):
    m = record["meta"]
    net = root / (trainer.training.recipe_stem(m["settings"]) + ".nvt")
    if (b.engines.digest(net), b.engines.digest(binary)) != (m["sha256"], m["engine_sha256"]):
        raise ValueError("use the original weights and engine")
    out = {}
    for s in SCALES:
        out[s] = trainer.assay(
            net, sections, binary, f"{record['arm']}-trace-{s}", final=True, write_scale=s
        )
        print(s, out[s]["elapsed_s"], flush=True)
    return out


def delta(items, left, right, control):
    a = b.flags(items, left)
    c = b.flags(items, right)
    totals = Counter(n=len(a), before=sum(a), now=sum(c))
    for base, new, x, y in zip(left, right, a, c, strict=True):
        if base["prompt_tokens"] != new["prompt_tokens"]:
            raise ValueError("different inputs")
        totals["lost"] += int(x and not y)
        totals["gained"] += int(y and not x)
        totals["changed"] += int(base["ids"] != new["ids"])
    if control and (totals["changed"] or a != c):
        raise ValueError("matched explicit scale did not reproduce")
    return totals


def report(trial, record, sections):
    ports = trainer.expected_ports()
    meta = record["meta"]
    if (
        tuple(trial) != SCALES
        or meta["settings"][meta["settings"].index("--writes") + 1] != SCALES[0]
    ):
        raise ValueError("different scales")
    base = record["stages"][-1]
    result = {}
    for s, obs in trial.items():
        ext = trainer.verify_stage(obs, sections, ports, meta, True, write_scale=s)
        if obs["model"] != f"{record['arm']}-trace-{s}":
            raise ValueError("different treatment")
        if s == SCALES[0] and base["external"] != obs["external"]:
            raise ValueError("terminal regression control changed")
        _, _, joint_hits = trainer.scores(obs, sections)
        by = {
            k: delta(items, base["answers"][k], obs["answers"][k], s == SCALES[0])
            for k, items in sections.items()
        }
        for name, c in by.items():
            print(
                "change",
                record["arm"],
                s,
                name,
                *(c[k] for k in ("n", "before", "now", "changed", "lost", "gained")),
            )
        result[s] = sum(by[k]["before"] - by[k]["now"] for k in t.HELD)
        print(
            "net lost",
            record["arm"],
            s,
            result[s],
            "eight",
            sum(joint_hits.values()),
            "separate",
            ext["correct"],
            "cost",
            *(obs[k] for k in ("elapsed_s", "cpu_s", "peak_rss_kib")),
        )
    return result


def meets(loss):
    if set(loss) != set(joint.ARMS) or any(
        set(row) != set(SCALES) or row["0.65"] != 0 for row in loss.values()
    ):
        raise ValueError("incomplete or mismatched comparison")
    full = loss["all"]
    return (
        full["0"] >= 32
        and 0 <= full["0.325"] <= full["0"]
        and sum(v["0"] > 0 for k, v in loss.items() if k != "all") >= 2
    )


def compare(folder, root):
    runs = {n: b.read(folder / f"{n}-{trainer.SEED}.json.gz") for n in joint.ARMS}
    joint.design(runs)
    panels = trainer.profiles(root)
    effects = {}
    for name, run in runs.items():
        trainer.report(run, root)
        trials = b.read(folder / f"traces-{name}-{trainer.SEED}.json.gz")
        effects[name] = report(trials, run, panels)
    print("losses", effects, "passed", meets(effects))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("training", type=Path, nargs="?")
    cli.add_argument("--graphs", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--data", type=Path, required=True)
    args = cli.parse_args()
    if args.training:
        record = b.read(args.training)
        trainer.report(record, args.data)
        sections = trainer.profiles(args.data)
        if args.graphs:
            if not args.binary or args.archive.exists():
                cli.error("specify --binary and a fresh archive")
            b.save(args.archive, capture(record, sections, args.graphs, args.binary))
        report(b.read(args.archive), record, sections)
    else:
        if args.graphs or args.binary:
            cli.error("supply the training archive to capture new answers")
        compare(args.archive, args.data)
