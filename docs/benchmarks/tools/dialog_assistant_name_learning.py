"""Does keeping the first word part but varying its partner support new names?"""

import argparse
from collections import Counter
from dataclasses import replace
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import dialog_assistant_contrast as contrast
import dialog_assistant_name_parts as p

t, b, trainer, lex = p.t, p.b, p.trainer, p.trainer.lex
ARMS = ("single", "varied")
SLOTS = "words.txt"
BASE = 12544
COUNT = 3072
OFFSETS = {
    2: (1, -1, 3, -3),
    3: (2, -2, 5, -5),
    4: (1, -1, 2, -2),
    5: (1, -1, 3, -3),
    6: (2, -2, 5, -5),
    7: (3, -3, 5, -5),
}


def extend(arm, q):
    if arm not in ARMS or q.task not in p.TASKS or q.key.split("-")[1] != "train":
        raise ValueError("use only word or change exercises")
    index, style, flip, bit = map(int, q.key.split("-")[2:])
    words = t.THINGS if q.task == "word" else t.NAMES
    i, j = t.pairs(False)[index]
    dist = min(j - i, 16 - (j - i))
    mask = 1 + (dist - 2) % 3
    k = 8 if arm == "single" else OFFSETS[dist][style]
    ordered = (j, i) if flip else (i, j)
    suffixes = {words[v]: words[(v + k) % 16] for pos, v in enumerate(ordered) if mask & (1 << pos)}
    left, right = map(words.__getitem__, ordered)
    if k % 16 in (0, 4, 12) or {left, right} & set(suffixes.values()):
        raise ValueError("held partner or repeated part")
    render = t.select if q.task == "word" else t.change
    if render(left, right, bit, style) != (q.prompt, q.answer):
        raise ValueError("changed original")
    prompt, answer = render(
        left + suffixes.get(left, ""), right + suffixes.get(right, ""), bit, style
    )
    return replace(q, prompt=prompt, answer=answer), suffixes


def lessons(arm):
    rows = t.training()[:COUNT]
    exercises = [extend(arm, q) for q in rows]
    texts = {ex.prompt for ex, _ in exercises}
    other = {q.prompt for q in (*t.training(), *t.panel())}
    other.update(q.prompt for panel in p.panels().values() for q in panel)
    if len(texts) != COUNT or texts & other:
        raise ValueError("duplicate or non-exclusive training")
    for task in p.TASKS:
        inputs = Counter()
        answers = Counter()
        for q, (new, suffix) in zip(rows, exercises, strict=True):
            if q.task == task:
                inputs.update(suffix.items())
                if q.answer in suffix:
                    answers[q.answer, suffix[q.answer]] += 1
                if new.answer != q.answer + suffix.get(q.answer, ""):
                    raise ValueError("wrong extended answer")
        size = 1 if arm == "single" else 8
        if (
            len(inputs) != 16 * size
            or set(inputs.values()) != {128 // size}
            or set(answers) != set(inputs)
            or set(answers.values()) != {64 // size}
        ):
            raise ValueError("unbalanced name parts")
    return exercises


def material(arm, data):
    rows = lex.exercises(data) + [(q.prompt, q.answer) for q, _ in lessons(arm)]
    if len(rows) != BASE + COUNT or len({q for q, _ in rows}) != len(rows):
        raise ValueError("changed corpus")
    return rows


def selection():
    return "".join(f"{i}\n" for i in range(BASE))


def settings(arm, seed):
    if arm not in ARMS:
        raise ValueError("unknown lesson")
    return trainer.recipe("all", seed) + ["--lexicon", SLOTS]


def texts(arm):
    original = t.training()[:COUNT]
    return {
        text for q in [*original, *(v for v, _ in lessons(arm))] for text in (q.prompt, q.answer)
    }


def verify_tokens(arm, idx):
    ports = trainer.expected_ports()
    ids = p.port_ids(ports)
    p.d.signal.check_words(idx, texts(arm), ports)
    info = contrast.outline()
    lengths = []
    inputs, answers = Counter(), Counter()
    for i, (orig, (q, suffix)) in enumerate(zip(t.training()[:COUNT], lessons(arm), strict=True)):
        mapping = {ids[a]: ids[z] for a, z in suffix.items()}
        for old, new, count in ((orig.prompt, q.prompt, inputs), (orig.answer, q.answer, answers)):
            expanded = [v for j in idx[old] for v in ([j, mapping[j]] if j in mapping else [j])]
            if expanded != idx[new]:
                raise ValueError("changed token boundaries")
            count.update(expanded)
        m, n = len(idx[q.prompt]), len(idx[q.answer]) + 1
        if m + n != info["lengths"][i] + len(suffix) + (orig.answer in suffix) or n != 2 + (
            orig.answer in suffix
        ):
            raise ValueError("length mismatch")
        lengths.append((m, n))
    answers[1] += COUNT
    inputs[0] += COUNT
    extra = {
        "transitions": sum(inputs.values()) + sum(answers.values()) - COUNT,
        "answers": sum(answers.values()),
    }
    if extra != {"transitions": sum(info["lengths"][:COUNT]) + 6144, "answers": 8192}:
        raise ValueError("unexpected additional exposure")
    return extra, lengths, inputs, answers


def encode(arm, root, engine):
    ports, idx = lex.coverage.read(
        engine, root / "train.tsv", lex.STANDARD, sorted(texts(arm)), lexicon=SLOTS
    )
    _, _, inputs, answers = verify_tokens(arm, idx)
    for i, (old, new) in enumerate(zip(trainer.expected_ports(), ports, strict=True)):
        if (
            new.text != old.text
            or new.prompt != old.prompt + inputs[i]
            or new.answer != old.answer + answers[i]
        ):
            raise ValueError("changed port or token frequency")
    return idx


def prepare(arm, root, data):
    root.mkdir(parents=True)
    (root / "train.tsv").write_text(lex.format_pairs(material(arm, data)), encoding="utf-8")
    (root / SLOTS).write_text(selection(), encoding="ascii")


def check_data(data, engine):
    measured = []
    for arm in ARMS:
        with TemporaryDirectory() as d:
            root = Path(d) / arm
            prepare(arm, root, data)
            idx = encode(arm, root, engine)
            measured.append(verify_tokens(arm, idx))
    if measured[0] != measured[1]:
        raise ValueError("changed row lengths or token counts")
    return measured[0][0]


def collect(path, root, engine, arm, seed, data, learn):
    if learn:
        prepare(arm, root, data)
    idx = encode(arm, root, engine)
    if learn:
        trainer.training.train(
            root, settings(arm, seed), binary=engine, device=0, checkpoint_every=trainer.STAGES[0]
        )
    record = trainer.examine(root, engine, arm, seed, data, setup=settings)
    probe = p.d.capture(record, root, engine, cases=p.panels, verify=p.check, lexicon=SLOTS)
    b.save(path, {"training": record, "test": probe, "tokens": idx})


def endings(test):
    """After a correct first part, which second part follows? No forced prefix."""
    ids = p.port_ids(trainer.expected_ports())
    panels = p.panels()
    counts = {kind: Counter() for kind in ("target", "both")}
    for label, rows in test["probe"]["answers"].items():
        mask = p.MASKS[label]
        for q, reply in zip(panels[label], rows, strict=True):
            parts, index, _ = p.pieces(q)
            a, z = parts[index]
            if not (mask & (1 << index)) or reply["ids"][0] != ids[a]:
                continue
            words = t.THINGS if q.task == "word" else t.NAMES
            predicted = reply["ids"][1:2]
            if predicted == [1]:
                key = "stop"
            elif predicted == [ids[z]]:
                key = "requested"
            elif predicted == [ids[words[(words.index(a) + 8) % 16]]]:
                key = "opposite"
            else:
                key = "other"
            counts["both" if mask == 3 else "target"][key] += 1
    return counts


def report(item, data):
    r = item["training"]
    arm = r["arm"]
    if r["meta"]["lexicon_sha256"] != b.sha(selection()):
        raise ValueError("changed training lexicon")
    measured = verify_tokens(arm, item["tokens"])
    trainer.report(r, data, setup=settings, material=partial(material, arm), extra=measured[0])
    scores = p.report(item["test"], r)
    for kind, by in endings(item["test"]).items():
        if sum(by.values()) != sum(scores[task][kind]["first"] for task in p.TASKS):
            raise ValueError("unmatched first parts")
        print(arm, kind, "after first", dict(by))
    return scores, measured


def effect(single, varied):
    def total(scores, kind):
        return sum(scores[task][kind]["right"] for task in p.TASKS)

    def gain(kind):
        return total(varied, kind) - total(single, kind)

    return {
        "primary": total(varied, "target") >= 48
        and min(varied[k]["target"]["right"] for k in p.TASKS) >= 16
        and gain("target") >= 32
        and gain("bare") >= -10,
        "both": total(varied, "both") >= 48 and gain("both") >= 32,
    }


def compare(folder, data, seed):
    values = []
    for arm in ARMS:
        item = b.read(folder / f"partners-{arm}-{seed}.json.gz")
        rec = item["training"]
        if rec["arm"] != arm or rec["seed"] != seed:
            raise ValueError("different experiment")
        scores, measured = report(item, data)
        signature = (
            rec["meta"]["engine_sha256"],
            measured,
            [
                tuple(row[k] for k in ("update", "phase", "transitions", "targets"))
                for row in rec["curve"]
            ],
        )
        if values and values[0][1] != signature:
            raise ValueError("changed training budget")
        values.append((scores, signature))
    print("criteria", effect(*(v[0] for v in values)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--seed", type=int, default=trainer.SEED)
    cli.add_argument("--arm", choices=ARMS)
    cli.add_argument("--binary", type=Path)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--train", type=Path)
    group.add_argument("--evaluate", type=Path)
    args = cli.parse_args()
    root = args.train or args.evaluate
    if root:
        if not args.binary or not args.arm or args.archive.exists():
            cli.error("specify --binary, --arm and a fresh destination")
        if args.train:
            print("extra", check_data(args.data, args.binary), flush=True)
        collect(args.archive, root, args.binary, args.arm, args.seed, args.data, bool(args.train))
    if args.archive.is_dir():
        compare(args.archive, args.data, args.seed)
    else:
        report(b.read(args.archive), args.data)
