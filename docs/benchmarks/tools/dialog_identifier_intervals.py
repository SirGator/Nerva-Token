"""Train German identifier tasks while varying only the time before the answer marker."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import dialog_identifier_pause as timing

d = timing.d
base, p, r = d.base, d.p, d.archive
EVAL = (
    "none",
    "before1",
    "before2",
    "before3",
    "before4",
    "after1",
    "after2",
    "period",
    "question",
    "comma",
)
ARMS = {
    "plain": None,
    "one": ("choose", -1, (1,), 1),
    "outer": ("within", -1, (0, 2), 1),
    "near": ("within", -1, (0, 1, 2), 1),
    "batch": ("choose", -1, (0, 1, 2), 1),
    "early": ("within", -2, (0, 1, 2), 1),
    "late": ("within", -1, (0, 2, 4), 2269),
}
UPDATES = 18 * 8064 // 32


def recipe(seed, arm):
    settings = d.recipe(seed)
    spec = ARMS[arm]
    if spec:
        mode, at, durations, start = spec
        runs, tail = divmod(UPDATES + 1 - start, len(durations))
        if tail or runs * sum(durations) != UPDATES:
            raise ValueError("unbalanced pause budget")
        delays = ",".join(f"{at}:{n}" if n else "0" for n in durations)
        settings += ["--input-pauses", mode, delays, start]
    return settings


def fit(root, binary, arm, seed):
    if d.prepare(root, binary, "terminal") != d.counts("terminal"):
        raise ValueError("training panel changed")
    path = base.jobs.train(root, recipe(seed, arm), binary=binary, device=0, checkpoint_every=6)
    with path.with_suffix(".tsv").open() as f:
        curve = list(csv.DictReader(f, delimiter="\t"))
    meta = json.loads(path.with_suffix(".meta").read_text())
    rows = []
    for mode in EVAL:
        _, before, after = timing.SCHEDULE[mode]
        args = SimpleNamespace(
            binary=binary,
            device=0,
            plain=False,
            label=f"{arm}-{mode}",
            checkpoint=path,
            prompt_wait=before,
            response_wait=after,
        )
        rows.append(base.engines.direct(args, timing.questions(mode)))
    args = SimpleNamespace(
        binary=binary, device=0, plain=False, label=arm + "-common", checkpoint=path
    )
    return {
        "seed": seed,
        "arm": arm,
        "ports": d.lex.PORTS,
        "curve": curve,
        "meta": meta,
        "measurements": rows,
        "common": base.engines.direct(args, base.prompts()),
    }


def options(mode):
    _, before, after = timing.SCHEDULE[mode]
    opts = ["--device", "0", "batch"]
    if before:
        opts += ["--prompt-wait", str(before)]
    if after:
        opts += ["--response-wait", str(after)]
    return opts


def outcomes(qs, rows):
    marks = [p.grade(q, row) for q, row in zip(qs, rows, strict=True)]
    complete = set()
    for i in range(0, len(qs), 2):
        a, b = qs[i : i + 2]
        if (a.name[::-1], a.op, a.n) != (b.name, b.op, b.n) or a.name == b.name:
            raise ValueError("not a reversal pair")
        if marks[i]["correct"] and marks[i + 1]["correct"]:
            complete.add((a.name, a.op, a.n))
    if len({(q.name, q.op, q.n) for q in qs}) != len(qs) or len(qs) != 512:
        raise ValueError("lost pair identities")
    return complete, sum(marks, Counter())


def verify(data):
    arm, seed, m, curve = data["arm"], data["seed"], data["meta"], data["curve"]
    steps, targets = d.counts("terminal")
    if (
        m["settings"] != list(map(str, recipe(seed, arm)))
        or m["lexicon_sha256"] != p.sha(d.lex.selection())
        or data["ports"] != d.lex.PORTS
        or m["device"] != 0
        or int(curve[-1]["transitions"]) != steps * 18
        or int(curve[-1]["targets"]) != targets * 18
        or int(curve[-1]["update"]) != UPDATES
    ):
        raise ValueError("training mismatch")
    dataset = [tuple(line.split("\t")) for line in d.corpus("terminal").splitlines()]
    base.audit.inspect_run(m, curve, [], dataset, [], "practice")
    ordinary = data["measurements"][0]["records"]
    stats = {}
    for mode, obs in zip((*EVAL, "common"), [*data["measurements"], data["common"]], strict=True):
        if (
            obs["model"] != arm + "-" + mode
            or obs["sha256"] != m["sha256"]
            or obs["engine_sha256"] != m["engine_sha256"]
            or obs["options"] != options("none" if mode == "common" else mode)
            or min(obs[k] for k in ("elapsed_s", "cpu_s", "peak_rss_kib")) <= 0
        ):
            raise ValueError("invalid test condition")
        rows = obs["records"]
        if mode == "common":
            common = [p.grade(q, row) for q, row in zip(base.prompts(), rows, strict=True)]
            continue
        extra = len(timing.SCHEDULE[mode][0])
        if any(
            row["prompt_tokens"] != z["prompt_tokens"] + extra
            for row, z in zip(rows, ordinary, strict=True)
        ):
            raise ValueError("unexpected stimulus duration")
        stats[mode] = outcomes(timing.questions(mode), rows)
    return stats, common


def check_reference(data, reference):
    earlier = reference["distance"]
    if (
        data["arm"] != "plain"
        or earlier["arm"] != "terminal"
        or data["seed"] != earlier["seed"]
        or data["meta"]["sha256"] != reference["sha256"]
        or data["common"]["records"] != reference["records"]
    ):
        raise ValueError("unmatched prior control or common responses")
    first = d.ARMS.index("terminal") * 512
    old = earlier["test"]["records"][first : first + 512]
    probes = data["measurements"][0]["records"]
    if len(old) != 512 or probes != [dict(v, key="none-" + v["key"]) for v in old]:
        raise ValueError("different terminal answers")


def describe(data):
    stats, common = verify(data)
    m, c = data["meta"], data["curve"][-1]
    print(
        "train",
        data["arm"],
        data["seed"],
        c["update"],
        c["transitions"],
        c["targets"],
        c["train_nll"],
        c["neurons"],
        c["edges"],
        m["elapsed_s"],
        m["cpu_s"],
        m["peak_rss_kib"],
        m["sampled_peak_mib"],
    )
    print("mode correct both name op number limit")
    for mode, (good, s) in stats.items():
        print(mode, s["correct"], len(good), s["name"], s["op"], s["number"], s["length"])
    groups = [
        ("none", "before1", "before2"),
        EVAL[:5],
        ("none", "period"),
        ("period", "question", "comma"),
    ]
    for group in groups:
        print("all", ",".join(group), len(set.intersection(*(stats[k][0] for k in group))))
    print("common", sum(i["correct"] for i in common), len(common))
    costs = [*data["measurements"], data["common"]]
    print(
        "test s cpu KiB",
        sum(a["elapsed_s"] for a in costs),
        sum(a["cpu_s"] for a in costs),
        max(a["peak_rss_kib"] for a in costs),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--arm", choices=ARMS)
    cli.add_argument("--reference", type=Path)
    cli.add_argument("--seed", type=int, default=16464)
    a = cli.parse_args()
    if a.train:
        if not a.binary or not a.arm or a.archive.exists():
            cli.error("specify --binary, --arm and a new archive")
        r.write(a.archive, fit(a.train, a.binary, a.arm, a.seed))
    data = r.read(a.archive)
    if a.reference:
        check_reference(data, r.read(a.reference))
    describe(data)
