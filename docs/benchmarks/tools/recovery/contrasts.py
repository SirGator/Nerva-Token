"""Direct and indirect counterfactuals, incomplete evidence and changed surface forms."""
from dataclasses import replace
from itertools import product

from .frozen import Request
from .score import panel
from .tasks import LETTERS, permute


def variants(world, split):
    """Same ordered IDs within each intervention. Incomplete cases have two possible targets."""
    known, novel = split, "novel-" + split
    entries = [q for q in panel(world, "A", split) if q.kind == "alias"]
    result = {"alias": entries, "alias-fact": world.panel("A", known, ("alias-fact",))}
    for label in ("no-link", "unrelated", "contradiction", "chain"):
        rows = []
        for q in entries:
            nickname, rest = q.prompt[:2], q.prompt[6:]
            roster = world.names("A") if q.left in world.names("A") else world.rosters[split]
            extra = next(n for n in roster if n not in (q.left, q.right, nickname))
            inputs = {
                "no-link": rest,
                "unrelated": f"{nickname}={extra}|{rest}",
                "contradiction": f"{nickname}={q.left}|{nickname}={q.right}|{rest}",
                "chain": f"{extra}={nickname}|{q.prompt[:-2]}{extra}",
            }
            rows.append(replace(q, prompt=inputs[label]))
        result[label] = tuple(rows)
    # Newly combined categories. B was never practiced in one premise with A.
    for sign, (d1, d2) in enumerate((("A", "B"), ("B", "A"))):
        rows = []
        for q in world.panel("A", novel, ("rule",)):
            i, j, side = list(product(range(2), repeat=3))[q.index]
            key = world.cues(d1)[i]
            other = world.cues(d2)[j]
            text = f"{q.left}{key}|{q.right}{other}{world.marks[1]}{q.prompt[-2:]}"
            answer = (world.targets(d1)[i], world.targets(d2)[j])[side] + "."
            rows.append(replace(q, prompt=text, answer=answer))
        result["cross-" + ("AB" if sign == 0 else "BA")] = tuple(rows)
    return result


def final_names(world, domain, split):
    """Reserved after-training check with eight previously absent doubled names."""
    names = world.rosters[split]
    replacements = dict(zip(names, (c*2 for c in permute(LETTERS, world.seed, "repeat")), strict=True))
    cases = []
    for q in world.panel(domain, "novel-" + split):
        text = q.prompt
        for a,b in replacements.items():
            text = text.replace(a,b)
        if world.solve(text, domain) != q.answer:
            raise ValueError("unsound renaming")
        cases.append(replace(q, left=replacements[q.left], right=replacements[q.right], prompt=text))
    return tuple(cases)


def retrieval(w, cases, kind):
    """No requested context contains a target digit."""
    rows = []
    independent = w.panel("B", "train", ("rule",))[0].prompt if kind == "other-question" else ""
    for q in cases:
        prem, question = q.prompt[:-3], q.prompt[-3:]
        if kind in ("intact", "cells", "traces", "empty"):
            r = Request(prem, question, cut=kind)
        elif kind.startswith("pause"):
            r = Request(prem, question, pause=int(kind[5:]))
        elif kind.startswith("wait"):
            r = Request(q.prompt, wait=int(kind[4:]))
        elif kind == "separator":
            r = Request(prem + "|" + question)
        else:
            d = "A" if w.cues("A")[0] in prem or w.cues("A")[1] in prem else "B"
            other = "B" if d == "A" else "A"
            contexts = {
                "matching": prem,
                "foreign": prem.translate(str.maketrans(w.cues(d), w.cues(other))),
                "filler": "|" * len(prem),
                "other-question": independent,
            }
            context = contexts[kind]
            if not set(context).isdisjoint("12."):
                raise ValueError("leaking context")
            r = Request(q.prompt, context=context)
        rows.append(r)
    return rows
