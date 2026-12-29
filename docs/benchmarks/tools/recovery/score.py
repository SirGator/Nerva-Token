"""Decode unmasked two-symbol records at fixed positions, including failed stops."""
from dataclasses import dataclass
from functools import lru_cache

from dialog_word_steps import sha
from .metrics import grouped
from .tasks import ALPHABET, WORLDS


@lru_cache(maxsize=128)
def panel(world, domain, split):
    return world.panel(domain, split) + world.panel(domain, "novel-" + split)


def questions(cases):
    return sha("".join(f"{q.prompt}\t{q.limit}\n" for q in cases))


def answers(obs, cases, alphabet=ALPHABET):
    raw = obs["outputs"]
    if (obs["questions"] != questions(cases) or len(raw) != 2 * len(cases)
            or not set(raw) <= set(alphabet) or any(q.limit != 2 for q in cases)):
        raise ValueError("unmatched sequence record")
    return [raw[i:i+2] for i in range(0, len(raw), 2)]


def fields(answer, target):
    return dict(correct=answer == target, first=answer[0] == target[0],
                invalid=answer[0] not in "12", early_stop=answer[0] == ".",
                missing_stop=answer[1] != ".")


@dataclass
class Scores:
    items: dict
    groups: dict

    def mean(self, *, individual=False):
        data = self.items if individual else self.groups
        return sum(data.values()) / len(data) if data else None


def paired(rows, *, worlds=WORLDS):
    """Match both worlds by name, question type and counterfactual index."""
    if set(rows) != set(worlds):
        raise ValueError("missing world")
    items = {}
    seen = None
    for mapping in worlds:
        parts = rows[mapping]
        keys = set()
        for label, cases, outputs in parts:
            for q, answer in zip(cases, outputs, strict=True):
                test = label + q.kind
                key = (test, q.left, q.right, q.index)
                if key in keys:
                    raise ValueError("duplicate observation")
                keys.add(key)
                items.setdefault(test, {})[(mapping, *key[1:])] = q.answer == answer
        if seen is not None and keys != seen:
            raise ValueError("unpaired worlds")
        seen = keys
    return {test: Scores(data, grouped(((k, k[1:3], y) for k, y in data.items()),
                                       8 * len(worlds)))
            for test, data in items.items()}


def split_panel(world, domain, split, obs):
    cases = panel(world, domain, split)
    raw = answers(obs, cases)
    n = 24 * len(world.pairs(domain, split))
    return (("", cases[:n], raw[:n]), ("new-", cases[n:], raw[n:]))
