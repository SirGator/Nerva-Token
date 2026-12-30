"""Paired switches that change one occurrence of one letter of a referring name."""
from collections import Counter
from dataclasses import replace
from functools import lru_cache
from itertools import product

from .tasks import WORLDS
from .transfer import crossed
from .variables import Program

EXPECTED = {"regular": dict(first=16, last=16, other=32, none=64),
            "mixed": dict(first=16, last=16, none=96),
            "within": dict(reversed=8, none=48)}
SHORTCUTS = ("left", "first", "last")


def relation(a, b):
    if a == b or len(a) != 2 or len(b) != 2:
        raise ValueError("two different two-letter names required")
    if a[0] == b[0]:
        return "first"
    if a[1] == b[1]:
        return "last"
    if a == b[::-1]:
        return "reversed"
    return "other" if set(a) & set(b) else "none"


def crossing(w):
    test, valid = w.rosters["test"], w.rosters["valid"]
    if (len(set(test+valid)) != 16 or any(a == b for a,b in test+valid)
            or not set(test+valid).isdisjoint(w.names("A")+w.names("B")+w.rosters["practice"])):
        raise ValueError("overlapping or repeated names")
    for a,b in product(test, valid):
        # One fixed, distinct alias for the unordered pair, independent of direction or world.
        alias = next(x for x in test if set(x).isdisjoint(a+b))
        for left,right in ((a,b),(b,a)):
            for q in w.block("A", "novel-test", left, right, "rule"):
                yield q
                name = (left,right)[q.index % 2]
                if isinstance(w, Program):
                    text = f"{q.prompt[:-3]}{alias}={name}|{alias}{w.marks[1]}"
                else:
                    text = f"{alias}={name}|{q.prompt[:-2]}{alias}"
                if w.solve(text, "A") != q.answer:
                    raise ValueError("changed reference value")
                yield replace(q, kind="alias", prompt=text)


@lru_cache(maxsize=256)
def questions(w, dataset):
    if dataset == "regular":
        qs = tuple(crossing(w))
    elif dataset == "mixed":
        qs = crossed(w,"A")
    elif dataset == "within":
        qs = w.panel("A", "novel-test")
    else:
        raise ValueError("unknown spelling condition")
    kinds = ("rule",) if dataset == "mixed" else ("rule","alias")
    counts = Counter((q.kind, relation(q.left,q.right)) for q in qs)
    expected = {(k,t):8*n for k in kinds for t,n in EXPECTED[dataset].items()}
    if (counts != expected or len({q.prompt for q in qs}) != len(qs)
            or len({q.key for q in qs}) != len(qs)):
        raise ValueError("unexpected balance of spelling contrasts")
    return qs


def shortcut(w, prompt, strategy):
    """Use only the received text and the world's category code, never the question index."""
    if isinstance(w, Program):
        left, right, *links, query = prompt.split("|")
        name = links[0][-2:] if links else query[:2]
    else:
        *links, left, right = prompt[:-3].split("|")
        name = links[0][-2:] if links else prompt[-2:]
    if strategy not in SHORTCUTS:
        raise ValueError("unknown name heuristic")
    col = 1 if strategy == "last" else 0
    chosen = left if strategy == "left" or name[col] == left[col] else right
    return w.targets("A")[w.cues("A").index(chosen[-1])] + "."


def check_switch(x,y):
    # Both sides must be distinguished by precisely the target reference.
    if (x.index % 2 or x.index+1 != y.index or x.key[:-1] != y.key[:-1]
            or len(x.prompt) != len(y.prompt) or x.answer == y.answer):
        raise ValueError("unmatched opposed assignment")
    delta = [(a,b) for a,b in zip(x.prompt,y.prompt,strict=True) if a != b]
    expected = [(a,b) for a,b in zip(x.left,x.right,strict=True) if a != b]
    if delta != expected:
        raise ValueError("wrong letter intervention")


def tally(block, results):
    """A block contains eight questions in each world, in the same order."""
    a,b = (block[m] for m in WORLDS)
    if (len(a) != 8 or [q.index for q in a] != list(range(8))
            or len({q.key[:-1] for q in a}) != 1
            or any(x.key != y.key or x.prompt != y.prompt or x.answer == y.answer
                   for x,y in zip(a,b,strict=True))):
        raise ValueError("different questions or unchanged world targets")
    hit = {m:[k.answer == y for k,y in zip(block[m], results[m], strict=True)] for m in WORLDS}
    correct = sum(map(sum, hit.values()))
    stats = Counter(items=correct, total=16, complete=int(correct==16), groups=1)
    for i in (2,4):  # MN and NM, with a choice of left or right reference.
        joint = True
        for m in WORLDS:
            check_switch(*block[m][i:i+2])
            success = all(hit[m][i:i+2])
            changed = results[m][i][0] != results[m][i+1][0]
            stats.update(switch=int(success), changed=int(changed), pairs=1)
            joint &= success
        stats.update(both=int(joint), displays=1)
    if stats["switch"] > stats["changed"] or correct > 12+stats["switch"]:
        raise ValueError("inconsistent matched responses")
    return stats


def score(worlds, dataset, outputs):
    groups = {}
    for m in WORLDS:
        for q,y in zip(questions(worlds[m], dataset), outputs[m], strict=True):
            if len(y) != 2:
                raise ValueError("unmatched answer length")
            p = groups.setdefault(q.key[:-1], {v:[] for v in WORLDS})
            p[m].append((q,y))
    totals = {}
    for (kind,left,right),record in groups.items():
        parts = {m:list(zip(*record[m],strict=True)) for m in WORLDS}
        counts = tally({m:v[0] for m,v in parts.items()}, {m:v[1] for m,v in parts.items()})
        key = relation(left, right)
        table = totals.setdefault(kind,{})
        for category in (key, "all"):
            table.setdefault(category,Counter()).update(counts)
    return totals


def calibrate(worlds, dataset):
    scores = {}
    for rule in SHORTCUTS:
        outputs = {m:[shortcut(w, q.prompt, rule) for q in questions(w, dataset)] for m,w in worlds.items()}
        scores[rule] = score(worlds, dataset, outputs)
        for t in scores[rule].values():
            for kind,n in EXPECTED[dataset].items():
                blind = rule == "left" or kind == rule
                factors = ((12,0,0,0,0) if blind else (16,1,4,4,2))
                keys = ("items","complete","switch","changed","both")
                if any(t[kind][k] != n*x for k,x in zip(keys,factors,strict=True)):
                    raise ValueError("different performance of fixed name heuristic")
    return scores
