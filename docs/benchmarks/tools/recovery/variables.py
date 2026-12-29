"""An independent surface form with sequential variable assignments and a trailing operator."""
from dataclasses import dataclass, replace
from functools import cached_property
import re

from .history import Plan
from .tasks import World

NAME = re.compile("[A-H]{2}")
SYNTAX = "variables-v1"


@dataclass(frozen=True)
class Program(World):
    syntax: str = SYNTAX

    def __post_init__(self):
        super().__post_init__()
        if self.syntax != SYNTAX:
            raise ValueError("unrecognized assignment grammar")

    @cached_property
    def original(self):
        return World(self.seed, self.mapping, self.alternate, self.rotate)

    def solve(self, prompt, domain):
        """Interpret assignments from left to right with no access to the case generator."""
        *statements, query = prompt.split("|")
        if (len(query) != 3 or query[-1] not in self.marks
                or len(statements) not in (2,3) or not NAME.fullmatch(query[:-1])):
            raise ValueError("invalid query")
        symbols = {}
        values = dict(zip(self.cues(domain), self.targets(domain), strict=True))
        for index, statement in enumerate(statements):
            name, sep, expr = statement.partition("=")
            if not sep or not NAME.fullmatch(name) or name in symbols:
                raise ValueError("invalid or duplicate variable")
            if index < 2:
                if expr not in values:
                    raise ValueError("unsupported literal")
                symbols[name] = (name, values[expr])
            else:
                if expr not in symbols or name != query[:-1]:
                    raise ValueError("unresolved or unused reference")
                symbols[name] = symbols[expr]
        if query[:-1] not in symbols:
            raise ValueError("undefined variable")
        base, value = symbols[query[:-1]]
        return (value if query[-1] == self.marks[1] else self.fact(base, domain)) + "."

    def block(self, domain, split, left, right, kind):
        """Keep worlds, names, paired labels and question order. Move the query operator last."""
        result = []
        for q in self.original.block(domain, split, left, right, kind):
            i, j, side = q.index >> 2, (q.index >> 1) & 1, q.index & 1
            a, b = self.cues(domain)[i], self.cues(domain)[j]
            prefix = f"{left}={a}|{right}={b}|"
            name = (left, right)[side]
            if kind in ("alias", "alias-fact"):
                alias = q.prompt[:2]
                prefix += f"{alias}={name}|"
                name = alias
            marker = self.marks[int(kind in ("rule", "alias"))]
            text = prefix + name + marker
            if self.solve(text, domain) != q.answer:
                raise ValueError("translated answer differs from interpreted program")
            result.append(replace(q, prompt=text))
        return tuple(result)


@dataclass(frozen=True)
class VariablePlan(Plan):
    syntax: str = SYNTAX

    def world(self, seed, mapping):
        return Program(seed, mapping, rotate=self.rotate and seed % 4 >= 2, syntax=self.syntax)
