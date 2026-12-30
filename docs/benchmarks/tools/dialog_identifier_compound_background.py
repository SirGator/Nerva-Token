"""Train with unrelated histories and test the same unseen names after five prefixes."""

import argparse
from collections import Counter
from pathlib import Path

import dialog_background as b
import dialog_identifier_compound_prefix as h

x = h.x
r = x.r
BASE = ("mix", "stream")
EXTRA = ("quiet", "spaces", "prose")
ARMS = BASE + EXTRA
SPACES = " " * 256 + "\n"
CONTENT = {"spaces": x.p.sha(SPACES), "prose": b.DIGEST}
DURATIONS = (0, 0, 0, 0, 4, 8, 16, 32)
CONTEXTS = ("baseline", "clarify", "reorder", "clouds", "request")


def recipe(arm):
    if arm not in ARMS:
        raise ValueError("unsupported background")
    settings = x.recipe(arm if arm in BASE else "mix")
    if arm == "quiet":
        settings += ["--quiet-start", ",".join(str(2 * t) for t in DURATIONS), 1]
    if arm in CONTENT:
        settings += ["--background", "background.txt", max(DURATIONS)]
    return settings


def budget(arm):
    if arm in BASE:
        return *x.budget(arm), 0
    settings = recipe(arm)
    transitions, targets = x.budget("mix")
    epochs, batch, _, _, _, ticks = map(int, settings[:6])
    units, tail = divmod(epochs * x.B, batch * len(DURATIONS))
    if tail or ticks != 2:
        raise ValueError("incomplete or mistimed exposure block")
    extra = units * batch * sum(DURATIONS)
    return transitions + (extra if arm in CONTENT else 0), targets, ticks * extra


def stimulus(arm, prose):
    if arm == "spaces":
        return SPACES
    if arm == "prose":
        if prose is None or h.engines.digest(prose) != b.DIGEST:
            raise ValueError("expected pinned training-only paragraphs")
        text = prose.read_text(encoding="utf-8")
        if (
            len(text.splitlines()) != 512
            or any(q.name in text for q in x.cases())
            or any(s.strip() and s.strip() in text for s in h.PREFIXES.values())
        ):
            raise ValueError("unexpected background overlap")
        return text
    return None


def train(root, binary, arm, prose=None):
    if arm not in EXTRA:
        raise ValueError("reuse the archived reference")
    text = stimulus(arm, prose)
    x.prepare(root, binary, "mix")
    if text is not None:
        (root / "background.txt").write_text(text, encoding="utf-8")
    path = x.base.jobs.train(root, recipe(arm), binary=binary, device=0, checkpoint_every=9)
    return x.capture(path, binary, arm)


def verify(record):
    arm, m, curve = record["arm"], record["meta"], record["curve"]
    if m.get("background_sha256") != CONTENT.get(arm):
        raise ValueError("unexpected background source")
    if arm in BASE:
        return x.verify(record)
    if (
        m["settings"] != list(map(str, recipe(arm)))
        or m["lexicon_sha256"] != x.lex.LEXICON
        or m["device"] != 0
        or m["checkpoint_every"] != 9
        or (int(curve[-1]["transitions"]), int(curve[-1]["targets"])) != budget(arm)[:2]
    ):
        raise ValueError("wrong training setup")
    examples = [tuple(v.split("\t")) for v in x.corpus("mix").splitlines()]
    x.base.audit.inspect_run(m, curve, [], examples, [], "practice", lessons=x.schedule("mix"))
    return x.audit_results(record)


def intersection(hits):
    if set(hits) != set(CONTEXTS) or any(len(xs) != 96 for xs in hits.values()):
        raise ValueError("need exactly five complete panels")
    common = [all(v) for v in zip(*hits.values(), strict=True)]
    return sum(common), sum(all(common[j : j + 4]) for j in range(0, 96, 4))


def score(model, data):
    common, stages = x.describe(model, verify)
    name = model["arm"]
    m = model["meta"]
    if (m["sha256"], m["engine_sha256"]) != (data["model"], data["engine"]):
        raise ValueError("prefix test changed model or engine")
    panel = h.ref.items()
    by_key = {v["key"]: v for v in model["final"]["records"]}
    original = [by_key[q.key] for q in panel]
    hits = {}
    for (label, mode, n), rows in h.parse(data, panel):
        counts, ok = h.ref.measure(rows)
        if label in ("baseline", "reset") and original != rows:
            raise ValueError("independent question replay changed")
        if label in CONTEXTS and mode == "intact":
            hits[label] = ok
        if mode == "intact" or label == "clarify" or (mode == "silent" and n == 24):
            print(
                "condition",
                name,
                label,
                mode,
                n,
                *(counts[k] for k in ("strict", "strict_pairs", "name", "op", "number", "double")),
            )
    groups = stages["final"]["novel", "together"][1]
    joint, all_four = intersection(hits)
    summary = joint, all_four, sum(hits["baseline"]), groups, common
    print("history", name, data["costs"], "extra_ticks", budget(name)[2])
    print("robust", name, *summary)
    return summary


def primary(values):
    joint, _, clean, groups, shared = values["prose"]
    return {
        "five": joint >= 40,
        "mix": joint >= values["mix"][0] + 16,
        "spaces": joint >= values["spaces"][0] + 8,
        "clean": clean >= 50,
        "reversals": groups >= 72,
        "shared": shared >= values["mix"][4] - 103,
    }


def file(directory, arm, history=False):
    key = "prefix" if history else "compound" if arm in BASE else "background"
    return directory / f"{key}-{arm}-{x.SEED}.json.gz"


def shared_hits(record, questions):
    return [
        bool(x.p.grade(q, row)["correct"])
        for q, row in zip(questions, record["shared"]["records"], strict=True)
    ]


def compare(directory):
    values = {}
    questions = x.base.prompts()
    shared = {}
    previous = None
    for arm in ARMS:
        model = r.read(file(directory, arm))
        data = r.read(file(directory, arm, True))
        binding = (data["engine"], data["vocab"])
        if model["arm"] != arm or (previous is not None and previous != binding):
            raise ValueError("mismatched assignment, engine, prompt inventory or vocabulary")
        previous = binding
        values[arm] = score(model, data)
        shared[arm] = shared_hits(model, questions)
    print("shared breakdown", *ARMS)
    for group in dict.fromkeys(q.group for q in questions):
        indices = [i for i, q in enumerate(questions) if q.group == group]
        print(group, len(indices), *(sum(shared[a][i] for i in indices) for a in ARMS))
    print("paired mix, prose", Counter(zip(shared["mix"], shared["prose"], strict=True)))
    checks = primary(values)
    print("primary", all(checks.values()), checks)
    return values


def run(directory, binary, root, arm, prose):
    model_path, result_path = file(directory, arm), file(directory, arm, True)
    if result_path.exists():
        raise FileExistsError(result_path)
    if not model_path.exists():
        r.write(model_path, train(root, binary, arm, prose))
    model = r.read(model_path)
    if model["arm"] != arm:
        raise ValueError("unexpected arm")
    verify(model)
    data = h.capture_checkpoint(model, root, binary, recipe(arm))
    score(model, data)
    r.write(result_path, data)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--arm", choices=ARMS)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--prose", type=Path)
    args = cli.parse_args()
    if args.arm:
        if not (args.binary and args.root):
            cli.error("specify --binary and --root")
        run(args.directory, args.binary, args.root, args.arm, args.prose)
    else:
        compare(args.directory)
