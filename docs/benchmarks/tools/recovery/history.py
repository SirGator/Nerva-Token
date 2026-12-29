"""Curricula in a paired learning history. No test cases enter a lesson."""
from collections import Counter
from dataclasses import dataclass, replace
from itertools import chain, islice

from .schedule import BATCH, INDIRECT, batches
from .tasks import World, permute

SHORT = ("old", "unseen", "untrained")
SHORT_UPDATES = 512
EARLY_GRID = (0, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160, 192, 256, 384, 512)


def grid(lesson, updates, epochs):
    if lesson.startswith("early-"):
        if epochs + 1 != len(EARLY_GRID) or updates != EARLY_GRID[-1]:
            raise ValueError("early curves require 16 intervals over 512 steps")
        return EARLY_GRID
    if updates % epochs:
        raise ValueError("expected equal intervals")
    return tuple(i * updates // epochs for i in range(epochs + 1))


@dataclass(frozen=True)
class Plan:
    style: str = "twin"
    passes: int = 32
    b_passes: int = 8
    epochs: int = 16
    rotate: bool = True
    b_mode: str = "reset"

    def world(self, seed, mapping):
        return World(seed, mapping, rotate=self.rotate and seed % 4 >= 2)


@dataclass(frozen=True)
class Arm:
    parent: str | None
    lesson: str
    b: bool = False
    mode: str = "reset"


def arms(plan):
    result = {
        "A": Arm(None, "A"),
        "AB": Arm("A", "B", True, plan.b_mode),
        "onlyB": Arm(None, "B", True),
        "prior": Arm(None, "prior"),
        "priorB": Arm("prior", "B", True, plan.b_mode),
        "continueA": Arm("AB", "A", mode="continue"),
        "otherMode": Arm("A", "B", True, "continue" if plan.b_mode == "reset" else "reset"),
        "AA": Arm("A", "A", True, plan.b_mode),
        "outside": Arm("A", "outside", True, plan.b_mode),
        "flipF": Arm("A", "flipF", True, plan.b_mode),
        "flipR": Arm("A", "flipR", True, plan.b_mode),
        "refresh": Arm("A", "refresh", True, plan.b_mode),
        "refreshBlock": Arm("A", "refreshBlock", True, plan.b_mode),
        "mixB": Arm("A", "mixB", True, "reset"),
        "mixContinue": Arm("A", "mixB", True, "continue"),
        "delayed": Arm("AB-A", "B", True, plan.b_mode),
    }
    for source in ("AB", "onlyB", "priorB", "fresh"):
        for task in ("A", "new", "practice", *SHORT):
            if source == "fresh" and task == "A":  # already measured by initial acquisition
                continue
            result[source + "-" + task] = Arm(None if source == "fresh" else source, task)
            if task in SHORT:
                result[source + "-early-" + task] = Arm(None if source == "fresh" else source,
                                                       "early-" + task)
    return result


def unique_rule(w, steps, domain="A", split="practice"):
    # Cycle through all ordered pairs before reusing one. No factual targets.
    # Unlike old training pairs, practice names never enter initial lessons or evaluation.
    if domain not in ("A", "new") or split not in ("train", "practice"):
        raise ValueError("reserved question set")
    examples = {p: [w.block(domain, split, *p, k) for k in ("rule", "alias")]
                for p in w.pairs(domain, split)}

    def stream():
        i = 0
        while True:
            yield from permute(examples, w.seed, f"practice/{i}")
            i += 1
    order = stream()
    for i in range(steps):
        yield tuple(q for p in islice(order, 3) for q in examples[p][i % 2])


def unrelated(w, rows):
    """Match lengths and outputs using disjoint input ports. Decode the first cue."""
    labels = w.cues("new")
    filler = w.cues("B") + w.cues("prior")
    for i, batch in enumerate(rows):
        result = []
        for j, q in enumerate(batch):
            n = len(q.prompt)
            prefix = labels[int(q.answer[0]) - 1]
            # The remaining ports represent a nuisance sequence.
            tail = "".join(filler[(i * 13 + j * 7 + k * k + k // 3) % 4] for k in range(n-1))
            result.append(replace(q, kind="outside", prompt=prefix + tail))
        yield tuple(result)


def sequence(w, plan, arm):
    n = plan.b_passes if arm.b else plan.passes
    task = arm.lesson.removeprefix("early-")
    if task in SHORT:
        return list(unique_rule(w, SHORT_UPDATES, "new" if task == "untrained" else "A",
                                "train" if task == "old" else "practice"))
    if task == "practice":
        length = len(w.pairs("A", "train")) * n
        if plan.style in INDIRECT:
            length = length * 4 // 3
        return list(unique_rule(w, length))
    common = dict(style=plan.style)
    if task in ("A", "new", "B", "prior"):
        return list(batches(w, task, n, **common))
    if task in ("flipF", "flipR"):
        return list(batches(w, "A", n, **common, reverse="fact" if task == "flipF" else "rule"))
    other = batches(w, "B", n, **common)
    if task == "outside":
        return list(unrelated(w, other))
    if task == "mixB":
        return permute(other, w.seed, "mixed-b")
    if task in ("refresh", "refreshBlock"):
        # Replace one complete bundle in eight, preserving counterfactual blocks.
        rows = []
        width = 4 if plan.style in INDIRECT else 3
        for i, (a, b) in enumerate(zip(batches(w, "A", n, **common), other, strict=True)):
            rows.append(a if (i // width) % 8 == 4 else b)
        if task == "refresh":
            return rows
        return block_refresh(rows, width)
    raise ValueError(f"unknown lesson {task}")


def block_refresh(rows, width):
    """Keep A and B subsequences and the last A in each phase. Cluster A locally."""
    quarter = len(rows) // 4
    if len(rows) % 4 or quarter % (8 * width):
        raise ValueError("unbalanced rehearsal windows")
    result = []
    for start, end in [(0, quarter), (quarter, 2 * quarter), (2 * quarter, len(rows))]:
        phase = rows[start:end]
        a = [r for i, r in enumerate(phase) if (i // width) % 8 == 4]
        b = [r for i, r in enumerate(phase) if (i // width) % 8 != 4]
        tail = 3 * width
        result.extend(b[:-tail] + a + b[-tail:])
    return result


def audit(w, rows):
    """Count re-exposed A names, label cues and exactly repeated supervised answers."""
    a = w.panel("A", "train", ("fact", "rule", "alias", "alias-fact"))
    taught = {q.prompt: q.answer for q in a}
    names = set(w.names("A"))
    ports = set(w.cues("A"))
    counts = Counter()
    if any(len(row) != BATCH for row in rows):
        raise ValueError("unbalanced dose")
    for q in chain.from_iterable(rows):
        counts[q.kind] += 1
        counts["ticks"] += len(q.prompt) + 1 + 2
        if q.kind != "outside":
            name = q.left if q.index % 2 == 0 else q.right
            if name in names:
                counts["name"] += 1
                if q.kind in ("fact", "alias-fact") and q.answer[0] == w.fact(name, "A"):
                    counts["fact_correct"] += 1
            if not ports.isdisjoint(q.prompt):
                counts["cue"] += 1
        if q.prompt in taught:
            counts["same" if q.answer == taught[q.prompt] else "opposed"] += 1
    return dict(counts)
