"""Control predictive shortcuts by crossing prompt structure with identifier spelling."""

from collections import Counter
from dataclasses import replace
from functools import lru_cache
from itertools import product

import dialog_identifier_compound_cues as c

s, x, r = c.s, c.x, c.r
p = x.p
LAYOUTS = ("label", "inline")
POLICIES = ("linked", "crossed", "inverted")
ARMS = tuple(f"{k}-{policy}" for k, policy in product(LAYOUTS, POLICIES))
PERIODS = 4
REPEATS = 4
SIZE = 10752
EXERCISES = 5376
WIDTH = 32
BATCHES = SIZE // WIDTH
# A full pass over 24 unordered pairs, eight operations, both orientations,
# two name separators, two frames and two ways to place a period or header.
GROUP = 16


def digit(index, n):
    """Use a familiar digit different from the argument to the operation."""
    return str(1 + (n + index % 8) % 9)


def inline(name, n, op, position, style):
    task = p.requests(name, n)[p.OPS.index(op)][style]
    sentences = (task, x.d.HEADER)
    return " ".join(sentences[::-1] if position else sentences)


def render(q, layout, frame, style, other, position, i, tag):
    a, b = q.name.split("_")
    name = a + (digit(i, q.n) if other else "_") + b
    if not frame or layout in ("label", "speaker", "swiss"):
        text = q.prompt.replace(q.name, name)
        if frame:
            label = "now" if layout == "label" else layout
            text = text.replace(c.BASE, c.CUES[label])
        if position:
            text += "."
    elif layout == "inline":
        text = inline(name, q.n, q.op, position, style)
    else:
        raise ValueError("unrecognized secondary frame")
    return replace(q, name=name, prompt=text, key=tag + "-" + q.key)


@lru_cache(maxsize=1)
def common():
    # Preserve the exact old lexicalization rows and their physical indices.
    rows = x.samples("terminal")
    keep = set(map(int, x.lex.selection().splitlines()))
    if len(keep) != 5376 or any(
        (row.group != "compound") != (i in keep) for i, row in enumerate(rows)
    ):
        raise ValueError("incorrect vocabulary source")
    return tuple(q if i in keep else None for i, q in enumerate(rows)) + (None,) * 2688


@lru_cache(maxsize=1)
def order():
    return tuple(sorted(range(EXERCISES), key=lambda i: p.sha(f"ordered-crossing/{i}")))


def practice(arm, epoch):
    if arm not in ARMS or not 0 <= epoch < PERIODS:
        raise ValueError("unknown plan or period")
    layout, policy = arm.split("-")
    rows = []
    for j, q in enumerate(x.assignments("terminal")):
        i = j // 2
        flip = {"linked": False, "crossed": (i + epoch) % 2, "inverted": True}[policy]
        position = (i // 2 + epoch // 2) % 2
        for other in (0, 1):
            frame = int(flip) ^ other
            rows.append(render(q, layout, frame, i % 3, other, position, i, f"exercise-{other}"))
    if len(rows) != EXERCISES:
        raise ValueError("wrong number of paired forms")
    it = iter(rows[i] for i in order())
    full = [q if q is not None else next(it) for q in common()]
    if next(it, None) is not None:
        raise ValueError("unused questions")
    return full


def panel(layout):
    if layout not in LAYOUTS + ("speaker", "swiss"):
        raise ValueError("wrong test layout")
    result = []
    records = list(x.test_items(False, "terminal"))
    for j, q in enumerate(records[::2]):
        for frame, other, pos, direction in product(range(2), repeat=4):
            task = records[2 * j + direction]
            result.append(
                render(
                    task,
                    layout,
                    frame,
                    (j + 2) % 3,
                    other,
                    pos,
                    j + 3,
                    f"check-{layout}-{frame}-{other}-{pos}",
                )
            )
    return result


def witnesses():
    # The secondary frames never introduce one of the tested names in training.
    candidates = [*x.cases(), *x.base.prompts(), *s.fresh.items()]
    for layout in LAYOUTS:
        candidates.extend(panel(layout))
    return {q.prompt for q in candidates}, {q.answer for q in candidates}


def exercises(arm):
    prompts, answers = witnesses()
    blocks = []
    for epoch in range(PERIODS):
        rows = practice(arm, epoch)
        if (
            len(rows) != SIZE
            or {q.prompt for q in rows} & prompts
            or {q.answer for q in rows} & answers
            or len({q.prompt for q in rows}) != len({(q.prompt, q.answer) for q in rows})
        ):
            raise ValueError("overlap, ambiguity or wrong exposure count")
        blocks.append("".join(f"{q.prompt}\t{q.answer}\n" for q in rows))
    return "".join(blocks)


def lessons():
    return [[(i * SIZE, (i + 1) * SIZE)] for i in range(PERIODS)] * REPEATS


def ceiling(table):
    # Per-cue majority on the punctuation labels, with multiplicities.
    return sum(max(table[i, 0], table[i, 1]) for i in range(2))


def support(rows, ids):
    hist = Counter()
    for i, (prompt, answer) in enumerate(rows):
        v, target = ids[prompt], ids[answer]
        cue, t = v.count(326), target.count(97)
        if (
            cue > 1
            or t > 1
            or t != v.count(97)
            or t != answer.count("_")
            or cue != prompt.count(c.BASE)
        ):
            raise ValueError("wrong lexical cues")
        if common()[i] is None:
            hist[cue, t] += 1
        elif t or cue:
            raise ValueError("unexpected cue or punctuation on a lexicalization row")
    return [hist[i, j] for i, j in product(range(2), repeat=2)], ceiling(hist)


def table_for(arm):
    return {"linked": [2688, 0, 0, 2688], "crossed": [1344] * 4, "inverted": [0, 2688, 2688, 0]}[
        arm.split("-")[1]
    ]


def check_names(records, ids):
    """Both utterances must actually use the same three consecutive neuron IDs."""
    for q in records:
        if q.group != "compound":
            continue
        name = ids[q.name]
        if (
            len(name) != 3
            or name[1] not in {97, *range(51, 60)}
            or name[1] == 50 + q.n
            or ids[q.answer][:3] != name
            or not any(ids[q.prompt][i : i + 3] == name for i in range(len(ids[q.prompt]) - 2))
        ):
            raise ValueError("name did not use three identical ports in prompt and answer")


def inventory(root, binary, arm, corpus):
    rows = [tuple(line.split("\t")) for line in corpus.splitlines()]
    records = [q for epoch in range(PERIODS) for q in practice(arm, epoch) if q.group == "compound"]
    for layout in LAYOUTS:
        records.extend(panel(layout))
    words = dict.fromkeys(v for row in rows for v in row)
    words.update(dict.fromkeys(v for q in records for v in (q.prompt, q.name, q.answer)))
    ports, ids = x.lex.coverage.read(
        binary, root / "train.tsv", 256, list(words), lexicon="words.txt"
    )
    if [v.text.hex() for v in ports] != s.vocabulary():
        raise ValueError("port assignment changed")
    check_names(records, ids)
    result = []
    for epoch in range(PERIODS):
        block = rows[epoch * SIZE : (epoch + 1) * SIZE]
        hist, best = support(block, ids)
        if hist != table_for(arm):
            raise ValueError("wrong cue distribution")
        goals = sum(len(ids[a]) + 1 for q, a in block)
        transitions = sum(len(ids[q]) for q, a in block) + goals
        result.append([transitions, goals, hist, best])
    return result
