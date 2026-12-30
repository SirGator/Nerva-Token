"""Train a single direct graph and measure its developmental stages on disjoint German tasks."""

import argparse
import csv
import json
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import assistant_eval
import dialog_assistant_tokens as lex
import dialog_results as audit
import dialog_train as training

b = lex.b
t = b.t
SEED = 17034
STAGES = (6, 12, 18, 24)
ARMS = ("all", "oja", "structure", "fixed")
VOCAB = Path(__file__).resolve().parents[1] / "dialog-assistant" / "ports.json.gz"


def recipe(arm, seed):
    if arm not in ARMS:
        raise ValueError("unknown plasticity plan")
    settings = [
        24,
        64,
        lex.STANDARD,
        lex.CORE,
        40,
        2,
        0.005,
        seed,
        "fixed" if arm == "fixed" else "plastic",
        "--initial-memory",
        0.65,
        "--cell-gate",
        -1,
        4,
        -0.5,
        "--separate-spaces",
        "--writes",
        0.65,
        -0.5,
        12,
        -6,
        -12,
        "--cuda-pad",
        16,
        "--cuda-interleave",
        "--bias-adam",
        1,
    ]
    if arm in ("oja", "structure"):
        settings += ["--plasticity", "oja" if arm == "oja" else "growth,formation,pruning"]
    return settings


def sample(data):
    """Fixed practice accuracy probes. Take whole quartets, balanced across prompt styles."""
    train = t.training()
    rows = []
    for task in t.TASKS:
        subset = [q for q in train if q.task == task]
        groups = [subset[j : j + 4] for j in range(0, len(subset), 4)]
        styles = 8 if task in ("json", "expression") else 4
        for style in range(styles):
            ranked = sorted(
                groups[style::styles], key=lambda g: b.sha("joint-acquisition/" + g[0].key)
            )
            rows.extend(q for group in ranked[: 24 // styles] for q in group)
    reading = b.reading.inventory(data)[0]
    return tuple(rows) + tuple(
        sorted(reading, key=lambda r: b.sha("read-acquisition/" + r.key))[:64]
    )


def profiles(data):
    return {"seen": sample(data), **b.panels(data)}


def delays(settings):
    """Use the same clock for learning and evaluation in this joint dialogue study."""
    result = {}
    if "--input-pauses" in settings:
        i = settings.index("--input-pauses")
        if (
            settings.count("--input-pauses") != 1
            or i + 3 >= len(settings)
            or settings[i + 1] != "uniform"
            or int(settings[i + 3]) != 1
        ):
            raise ValueError("the joint assay expects uniform input gaps from the first update")
        gap = int(settings[i + 2])
        if not 0 < gap < 2**32 - 1:
            raise ValueError("invalid input gap")
        result["input_wait"] = gap
    for flag in ("--response-wait", "--output-wait"):
        if flag in settings:
            i = settings.index(flag)
            if settings.count(flag) != 1 or i + 1 == len(settings):
                raise ValueError("ambiguous response timing")
            n = int(settings[i + 1])
            if not 0 <= n < 2**32 - 1:
                raise ValueError("invalid waiting time")
            if n:
                result[flag[2:].replace("-", "_")] = n
    return result


def assay(net, panels, engine, label, *, final=False, write_scale=None, settings=()):
    items = [q for rows in panels.values() for q in rows]
    if final:
        items += list(b.engines.CASES)
    args = SimpleNamespace(
        binary=engine,
        checkpoint=net,
        label=label,
        device=0,
        plain=False,
        probe_write_scale=write_scale,
        **delays(settings),
    )
    obs = b.engines.direct(args, items)
    records = obs.pop("records")
    pos = 0
    by = {}
    for name, panel in panels.items():
        by[name] = b.record_keys(records[pos : pos + len(panel)])
        pos += len(panel)
    obs["answers"] = by
    if final:
        obs["external"] = records[pos:]
    return obs


def expected_ports():
    if (
        b.engines.digest(VOCAB)
        != "1f151c02408d441e1954dd805ef59a5a3e72c530e0ae5b4b4fe9b75c6e4e6b24"
    ):
        raise ValueError("the deposited inventory changed")
    profile = b.read(VOCAB)
    if profile["source"] != lex.TRAIN_SHA:
        raise ValueError("wrong training text in port inventory")
    (active,) = [r for r in profile["plans"] if r["merges"] == lex.STANDARD]
    return lex.verify_entry(active)


def learn(root, net, arm, seed, data, *, setup=recipe, lessons=None, material=lex.exercises):
    if root.exists():
        raise FileExistsError(root)
    root.mkdir(parents=True)
    file = root / "train.tsv"
    exercises = material(data)
    file.write_text(lex.format_pairs(exercises), encoding="utf-8")
    if lessons is not None:
        (root / "plan.txt").write_text(audit.lesson_text(lessons, len(exercises)), encoding="ascii")
    measured, _ = lex.coverage.read(net, file, lex.STANDARD, [])
    if measured != expected_ports():
        raise ValueError("new training program changed the vocabulary")
    return training.train(root, setup(arm, seed), binary=net, device=0, checkpoint_every=STAGES[0])


def examine(root, engine, arm, seed, data, *, setup=recipe):
    graph = root / (training.recipe_stem(setup(arm, seed)) + ".nvt")
    meta = json.loads(graph.with_suffix(".meta").read_text())
    if (
        meta["sha256"] != b.engines.digest(graph)
        or meta["engine_sha256"] != b.engines.digest(engine)
        or meta["training_sha256"] != b.engines.digest(root / "train.tsv")
        or meta["settings"] != list(map(str, setup(arm, seed)))
    ):
        raise ValueError("changed model, engine, file or setup")
    with graph.with_suffix(".tsv").open() as f:
        curve = list(csv.DictReader(f, delimiter="\t"))
    panels = profiles(data)
    observations = []
    for epoch in STAGES:
        final = epoch == STAGES[-1]
        with tempfile.TemporaryDirectory() as temp:
            path = graph
            if not final:
                snapshot = root / f"snapshots/epoch-{epoch:06d}.nvs"
                path = Path(temp) / "stage.nvt"
                subprocess.run([engine, "freeze", snapshot, path], check=True)
            result = assay(
                path,
                panels,
                engine,
                f"{arm}-{seed}-{epoch}",
                final=final,
                settings=meta["settings"],
            )
            observations.append(result)
            print(epoch, "s", result["elapsed_s"], flush=True)
    return {"arm": arm, "seed": seed, "meta": meta, "curve": curve, "stages": observations}


def verify_curve(
    record, data, ports, *, setup=recipe, lessons=None, material=lex.exercises, extra=None
):
    arm, seed, m, curve = (record[k] for k in ("arm", "seed", "meta", "curve"))
    if (
        m["settings"] != list(map(str, setup(arm, seed)))
        or m["device"] != 0
        or m["checkpoint_every"] != STAGES[0]
        or m["samples"] <= 0
        or m["sampled_peak_mib"] <= 0
    ):
        raise ValueError("wrong training configuration")
    rows = material(data)
    audit.inspect_run(m, curve, [], rows, [], "practice", lessons=lessons)
    info = lex.summarise(ports)
    if extra is not None:
        if (
            set(extra) != {"transitions", "answers"}
            or not 0 < extra["answers"] < extra["transitions"]
        ):
            raise ValueError("unexpected additional exposure")
        for key, n in extra.items():
            info[key] += n
    batch = int(m["settings"][1])
    updates, rest = divmod(len(rows), batch)
    if rest or not updates or int(curve[-1]["update"]) != updates * int(m["settings"][0]):
        raise ValueError("expected complete and equally sized epochs")
    for row in curve:
        if int(row["update"]) % updates == 0:
            epoch = int(row["update"]) // updates
            if (
                int(row["transitions"]) != info["transitions"] * epoch
                or int(row["targets"]) != info["answers"] * epoch
            ):
                raise ValueError("unexpected exposure")
    last = curve[-1]
    changes = [int(last[k]) for k in ("born", "formed", "pruned", "relays", "retired")]
    if min(changes) < 0 or (arm in ("fixed", "oja") and any(changes)):
        raise ValueError("unexpected development")
    if int(last["edges"]) != info["initial_edges"] + int(last["relays"]) + int(
        last["formed"]
    ) - int(last["pruned"]):
        raise ValueError("wrong edge count")
    if int(last["neurons"]) != info["initial_cells"] + int(last["born"]) - int(last["retired"]):
        raise ValueError("wrong cell count")


def verify_stage(obs, panels, ports, model, final, *, write_scale=None):
    options = ["--device", "0", "batch"]
    if write_scale is not None:
        options.extend(["--probe-write-scale", str(write_scale)])
    for name, n in delays(model["settings"]).items():
        options.extend(["--" + name.replace("_", "-"), str(n)])
    if (
        obs["options"] != options
        or model["engine_sha256"] != obs["engine_sha256"]
        or (obs["sha256"] == model["sha256"]) != final
        or (final and obs["bytes"] != model["bytes"])
        or min(obs[k] for k in ("elapsed_s", "cpu_s", "peak_rss_kib", "bytes")) <= 0
        or ("external" in obs) != final
        or list(panels) != list(obs["answers"])
    ):
        raise ValueError("changed graph, runtime or evaluation")
    for section, items in panels.items():
        outputs = obs["answers"][section]
        b.flags(items, outputs)
        for q, row in zip(items, outputs, strict=True):
            lex.verify_answer(row, ports, q.limit)
    if final:
        for q, row in zip(b.engines.CASES, obs["external"], strict=True):
            lex.verify_answer(row, ports, q.limit)
        return assistant_eval.metrics(obs["external"])


def scores(obs, panels):
    by = {}
    for key, items in panels.items():
        by[key] = b.detail(items, obs["answers"][key])
    pair, phrase = (b.flags(panels[k], obs["answers"][k]) for k in t.HELD)
    joint = Counter()
    for i in range(0, 768, 4):
        task = panels["pair"][i].task
        joint[task] += int(all(pair[i : i + 4]) and all(phrase[i : i + 4]))
    totals = {key: sum(stats.values(), Counter()) for key, stats in by.items()}
    return by, totals, joint


def objective(totals, joint):
    return (
        sum(joint.values()) >= 96
        and all(joint[k] >= 6 for k in t.TASKS)
        and totals["new"]["groups"] >= 24
        and totals["read"]["right"] >= 8
    )


def report(
    record, data, verbose=False, *, setup=recipe, lessons=None, material=lex.exercises, extra=None
):
    arm, seed, m, curve = (record[k] for k in ("arm", "seed", "meta", "curve"))
    ports = expected_ports()
    verify_curve(record, data, ports, setup=setup, lessons=lessons, material=material, extra=extra)
    panels = profiles(data)
    if len({v["sha256"] for v in record["stages"]}) != len(STAGES):
        raise ValueError("duplicated training stage")
    results = {}
    for epoch, obs in zip(STAGES, record["stages"], strict=True):
        if obs["model"] != f"{arm}-{seed}-{epoch}":
            raise ValueError("wrong stage")
        final = epoch == STAGES[-1]
        external = verify_stage(obs, panels, ports, m, final)
        by, total, joint = scores(obs, panels)
        print(
            arm,
            seed,
            epoch,
            "right",
            *(total[x]["right"] for x in panels),
            "quartets",
            *(total[x]["groups"] for x in ("seen", "pair", "phrase", "new")),
            "eight",
            sum(joint.values()),
            "passed",
            objective(total, joint),
        )
        if verbose:
            for task in (*t.TASKS, "read"):
                print(
                    task,
                    *(by.get(k, {}).get(task, {}).get("right", "-") for k in panels),
                    joint[task],
                )
            for sec in (*t.HELD, "new", "read"):
                print(sec, dict(total[sec]))
        if external:
            print("external regression", external)
        results[epoch] = (by, total, joint)
    print(
        "training",
        curve[-1][training.loss_field(m["settings"])],
        *(
            curve[-1][k]
            for k in ("neurons", "edges", "born", "formed", "pruned", "transitions", "targets")
        ),
        *(m[k] for k in ("elapsed_s", "cpu_s", "peak_rss_kib", "sampled_peak_mib", "bytes")),
    )
    print(
        "evaluation",
        sum(r["elapsed_s"] for r in record["stages"]),
        sum(r["cpu_s"] for r in record["stages"]),
        max(r["peak_rss_kib"] for r in record["stages"]),
    )
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--arm", choices=ARMS, default="all")
    cli.add_argument("--seed", type=int, default=SEED)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--train", type=Path)
    group.add_argument("--evaluate", type=Path)
    cli.add_argument("--verbose", action="store_true")
    args = cli.parse_args()
    directory = args.train or args.evaluate
    if directory:
        if not args.binary or args.archive.exists():
            cli.error("specify --binary and a fresh archive")
        if args.train:
            learn(directory, args.binary, args.arm, args.seed, args.data)
        output = examine(directory, args.binary, args.arm, args.seed, args.data)
        report(output, args.data, args.verbose)
        args.archive.parent.mkdir(parents=True, exist_ok=True)
        b.save(args.archive, output)
    else:
        report(b.read(args.archive), args.data, args.verbose)
