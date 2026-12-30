"""Change one digit of a four-digit date and compare the two neural output margins."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import median

import dialog_assistant_reading_steps as rs

s, b, t = rs.signal, rs.b, rs.trainer


def variant(q, k):
    y = q.answer
    if (
        q.task != "read"
        or len(y) != 4
        or not (y.isascii() and y.isdigit())
        or y[0] not in "12"
        or not 0 <= k < 4
        or q.prompt.count(y) != 1
        or y not in q.prompt.split("\n")[0]
    ):
        raise ValueError("one four-digit date in the evidence is required")
    digit = 3 - int(y[0]) if not k else (int(y[k]) + 5) % 10
    z = y[:k] + str(digit) + y[k + 1 :]
    return replace(q, key=f"{q.key}-swap-{k}", prompt=q.prompt.replace(y, z), answer=z)


def design(parts):
    panels = {}
    pairs = []
    for label, rows, count in zip(("train", "dev"), parts, (26, 9), strict=True):
        years = [
            q for q in rows if q.answer.isascii() and q.answer.isdigit() and len(q.answer) == 4
        ]
        if len(years) != count:
            raise ValueError("changed year panel")
        altered = []
        for q in years:
            for k in range(4):
                p = variant(q, k)
                pairs.append(((label, k), q, p))
                altered.append(p)
        panels[label] = years + altered
    return panels, pairs


def digit_ids(ports):
    ids = {}
    for i, p in enumerate(ports):
        if len(p.text) == 1 and p.text.isdigit():
            if not p.answer or not p.prompt or p.text.decode() in ids:
                raise ValueError("unknown or ambiguous digit")
            ids[p.text.decode()] = i
    if len(ids) != 10:
        raise ValueError("need ten individual digit ports")
    return ids


def delta(source, other, a, z):
    differences = [(i, u, v) for i, (u, v) in enumerate(zip(source, other, strict=True)) if u != v]
    if len(differences) != 1 or differences[0][1:] != (a, z):
        raise ValueError("expected exactly one changed input digit")
    return len(source) - differences[0][0]


def check_encoding(idx, pairs, ports):
    s.check_words(idx, s.queries(pairs), ports)
    ids = digit_ids(ports)
    spans = []
    for (_, k), q, p in pairs:
        for case in (q, p):
            if idx[case.answer] != [ids[d] for d in case.answer]:
                raise ValueError("answer must use four digit neurons")
        spans.append(delta(idx[q.prompt], idx[p.prompt], idx[q.answer][k], idx[p.answer][k]))
    return spans


def capture(model, root, engine, panels, pairs):
    meta = model["meta"]
    net = root / (t.training.recipe_stem(meta["settings"]) + ".nvt")
    digest = b.engines.digest
    if (digest(net), digest(engine), digest(root / "train.tsv")) != tuple(
        meta[k] for k in ("sha256", "engine_sha256", "training_sha256")
    ) or t.delays(meta["settings"]):
        raise ValueError("expected frozen standard graph")
    ports, idx = t.lex.coverage.read(engine, root / "train.tsv", t.lex.STANDARD, s.queries(pairs))
    if ports != t.expected_ports():
        raise ValueError("changed ports")
    spans = check_encoding(idx, pairs, ports)
    stimulation = s.stm("intact", pairs)
    probes = s.paths.replay(
        [engine, "--device", "0", "probe", net],
        stimulation,
        lambda lines: s.pack(lines, pairs, idx),
    )
    free = t.assay(net, panels, engine, "year-change", final=True)
    return {"device": 0, "spans": spans, "free": free, "probes": probes}


def analyse(data, model, panels, pairs):
    ports = t.expected_ports()
    ids = digit_ids(ports)
    meta = model["meta"]
    t.verify_stage(data["free"], panels, ports, meta, True)
    if data["free"]["external"] != model["stages"][-1]["external"]:
        raise ValueError("the original 66 control responses changed")
    if data["device"] != 0 or t.delays(meta["settings"]):
        raise ValueError("wrong runtime")
    replies = {v["key"]: v for part in data["free"]["answers"].values() for v in part}
    for key in ("seen", "read"):
        for row in model["stages"][-1]["answers"][key]:
            if row["key"] in replies and replies[row["key"]] != row:
                raise ValueError("repeated question changed output")
    runs = s.paths.unpack(data["probes"], s.FMT, s.stm("intact", pairs))
    stats = defaultdict(Counter)
    changes = defaultdict(list)
    for (name, q, p), span in zip(pairs, data["spans"], strict=True):
        prefix, a, z = s.fork([ids[d] for d in q.answer], [ids[d] for d in p.answer])
        rows = (next(runs), next(runs))
        free = (replies[q.key], replies[p.key])
        length = free[0]["prompt_tokens"]
        if not (
            len(prefix) == name[1] and free[1]["prompt_tokens"] == length and 1 <= span < length
        ):
            raise ValueError("unequal timing or position")
        hit, d = s.decision(prefix, a, z, rows, free, len(ports), "intact")
        hit.update(
            changed=rows[0][0] != rows[1][0],
            first=rows[0][0] == a,
            second=rows[1][0] == z,
            later=name[1] == 0 and rows[1][0] == ids[p.answer[1]],
            complete=all(
                b.correct(item, v["text"], v["stop"]) for item, v in zip((q, p), free, strict=True)
            ),
        )
        changes[name].append(d)
        stats[name].update(hit)
    if next(runs, None) is not None:
        raise ValueError("extra trial")
    return stats, changes


def run(args):
    panels, pairs = design(b.reading.inventory(args.data))
    for arm in rs.ARMS:
        filename = f"{arm}-{t.SEED}"
        model = b.read(args.archive / (filename + ".json.gz"))
        path = (args.root or args.archive) / ("year-change-" + filename + ".json.gz")
        if args.root and not path.exists():
            if not args.binary:
                raise ValueError("specify original binary")
            obs = capture(model, args.root / filename, args.binary, panels, pairs)
            analyse(obs, model, panels, pairs)
            b.save(path, obs)
        data = b.read(path)
        stats, changes = analyse(data, model, panels, pairs)
        for key, c in stats.items():
            print(
                arm,
                key[0],
                key[1] + 1,
                *[
                    c[k]
                    for k in (
                        "n",
                        "first",
                        "second",
                        "changed",
                        "positive",
                        "direction",
                        "both",
                        "reachable",
                        "complete",
                        "later",
                    )
                ],
                round(median(changes[key]), 7),
            )
        print(
            arm,
            "spans",
            min(data["spans"]),
            max(data["spans"]),
            "pass",
            stats["dev", 0]["both"] >= 6,
        )
        for v in (data["probes"]["costs"], data["free"]):
            print(
                arm,
                "seconds cpu KiB",
                *[v[k] for k in ("elapsed_s", "cpu_s", "peak_rss_kib")],
                flush=True,
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    run(cli.parse_args())
