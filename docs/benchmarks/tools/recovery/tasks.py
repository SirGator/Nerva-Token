"""Direct facts, role binding and indirect queries in two matched learning worlds."""
from dataclasses import dataclass
from functools import cached_property, lru_cache
from hashlib import sha256
from itertools import product
import re

LETTERS = "ABCDEFGH"
ALPHABET = "ABCDEF12?|.XYMNGH!=UVST"
WORLDS = ("12", "21")
# Independent category ports allow training on other contents without replaying M/N.
DOMAINS = {"A": "MN", "B": "XY", "prior": "UV", "new": "ST"}
KINDS = ("fact", "rule", "alias")
FORM = re.compile(r"(?:([A-H]{2})=([A-H]{2})\|)?([A-H]{2})([A-Z])\|([A-H]{2})([A-Z])([!?])([A-H]{2})")


def permute(sequence, seed, label):
    def rank(i):
        return sha256(f"retention/{seed}/{label}/{i}".encode()).digest()
    items = list(sequence)
    return [items[i] for i in sorted(range(len(items)), key=rank)]


def factors(symbols):
    """Round-robin factorization. Each unordered pair occurs exactly once."""
    ring = list(symbols)
    if not ring or len(ring) % 2 or len(set(ring)) != len(ring):
        raise ValueError("distinct even-sized roster required")
    result = []
    for _ in range(len(ring) - 1):
        half = len(ring) // 2
        result.append(tuple(zip(ring[:half], reversed(ring[half:]), strict=True)))
        ring = [ring[0], ring[-1], *ring[1:-1]]
    return result


@dataclass(frozen=True)
class Case:
    kind: str
    left: str
    right: str
    index: int
    prompt: str
    answer: str

    @property
    def key(self):
        return (self.kind, self.left, self.right, self.index)

    @property
    def limit(self):
        return 2


@dataclass(frozen=True)
class World:
    seed: int
    mapping: str
    alternate: bool = False
    rotate: bool = False

    def __post_init__(self):
        if self.mapping not in WORLDS:
            raise ValueError("unknown world")

    @cached_property
    def rosters(self):
        rounds = factors(permute(LETTERS, self.seed, "letters"))
        # Forward and reverse spellings always stay together.
        names = [tuple(x + y for pair in rnd for x, y in (pair, pair[::-1])) for rnd in rounds]
        return dict(A=names[0] + names[1], B=names[2] + names[3],
                    valid=names[4], test=names[5], practice=names[6])

    def names(self, domain):
        return self.rosters["B" if domain == "B" else "A"]

    @property
    def marks(self):
        return "!?" if self.seed % 2 == 0 else "?!"

    @lru_cache(maxsize=256)
    def facts(self, domain):
        # Each of the two matchings uses every letter exactly once per position.
        names = self.names(domain)
        offset = permute("12", self.seed, "facts/" + ("B" if domain == "B" else "A"))
        if domain != "prior" and not self.alternate:
            return {name: offset[i // 8] for i, name in enumerate(names)}
        # Orient each cycle of the two matchings. Every letter still has a
        # 1 and a 2 in each position, but exactly half of the facts change.
        values = {}
        for name in names:
            while name not in values:
                values[name], values[name[::-1]] = offset
                name = next(n for n in names if n[0] == name[1] and n != name[::-1])
        return values

    def fact(self, name, domain):
        if name not in self.facts(domain):
            raise ValueError("unidentifiable fact")
        return self.facts(domain)[name]

    def targets(self, domain):
        return "12" if domain == "B" else self.mapping

    def cues(self, domain):
        if self.rotate and domain in ("A", "new"):
            domain = "new" if domain == "A" else "A"
        return DOMAINS[domain]

    def solve(self, prompt, domain):
        """Independent parser. It only sees the serialized prompt and learned codebook."""
        match = FORM.fullmatch(prompt)
        if not match:
            raise ValueError("ill-formed question")
        alias, link, left, a, right, b, marker, name = match.groups()
        if left == right or a not in self.cues(domain) or b not in self.cues(domain):
            raise ValueError("ambiguous or unsupported premises")
        if alias is not None:
            if name != alias or alias in (left, right):
                raise ValueError("ambiguous reference")
            name = link
        lookup = {left: a, right: b}
        if name not in lookup:
            raise ValueError("missing evidence")
        if marker == self.marks[0]:
            return self.fact(name, domain) + "."
        return self.targets(domain)[self.cues(domain).index(lookup[name])] + "."

    @lru_cache(maxsize=256)
    def pairs(self, domain, split):
        if split in ("train", "valid", "test"):
            roster = self.names(domain)
            rounds = factors(permute(roster, self.seed, "pair-order"))
            chosen = {"train": rounds[:12], "valid": rounds[12:13], "test": rounds[13:]}[split]
        elif split in ("novel-valid", "novel-test", "practice"):
            roster = self.rosters[split.removeprefix("novel-")]
            chosen = factors(roster)
        else:
            raise ValueError("unknown split")
        return tuple((a, b) for r in chosen for pair in r for a, b in (pair, pair[::-1]))

    def block(self, domain, split, left, right, kind):
        """Eight counterfactuals. Outputs are never passed to the inference engine."""
        if kind not in KINDS + ("alias-fact",):
            raise ValueError("unknown question type")
        fact = kind in ("fact", "alias-fact")
        indirect = kind in ("alias", "alias-fact")
        roster = self.names(domain) if split in ("train", "valid", "test") else (
            self.rosters[split.removeprefix("novel-")]
        )
        alias = next(x for x in permute(roster, self.seed, left + right) if x not in (left, right))
        cues = self.cues(domain)
        result = []
        for i, j, side in product(range(2), repeat=3):
            name = (left, right)[side]
            header = alias + "=" + name + "|" if indirect else ""
            prompt = (header + left + cues[i] + "|" + right + cues[j]
                      + self.marks[int(not fact)] + (alias if indirect else name))
            target = self.fact(name, domain) if fact else self.targets(domain)[(i, j)[side]]
            answer = target + "."
            if self.solve(prompt, domain) != answer:
                raise ValueError("generator disagrees with parser")
            result.append(Case(kind, left, right, len(result), prompt, answer))
        return tuple(result)

    def panel(self, domain, split, kinds=None):
        if kinds is None:
            kinds = KINDS if split in ("train", "valid", "test") else ("rule", "alias")
        return tuple(case for a, b in self.pairs(domain, split) for kind in kinds
                     for case in self.block(domain, split, a, b, kind))
