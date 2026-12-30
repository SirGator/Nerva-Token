"""Frozen assignment controls with per-request, per-model and dose verification."""
from dataclasses import dataclass
from itertools import chain
from math import isfinite

from assistant_run import digest
from dialog_word_steps import sha
from .assignment_study import BRANCHES
from .behavior import COMPLETE, GROUPS, state
from .contrasts import final_names, retrieval
from .frozen import Request, drive, run
from .history import arms, sequence
from .score import answers, panel
from .signals import margins
from .tasks import ALPHABET

FINAL = tuple(name for name in BRANCHES if name != "prior") + ("AB16",)
TIMES = ("pause1", "pause4", "pause16", "wait1", "wait3")


def domain(name):
    if name == "prior":
        return "prior"
    return "new" if name.endswith("untrained") else "A"


def prelude(world, plan, learning):
    """Match the B curriculum, including waits and the teacher-forced first response."""
    rows = sequence(world, plan, arms(plan)["AB"])
    if sum(len(q.prompt) + 3 for q in chain.from_iterable(rows)) != learning["exposure"]["ticks"]:
        raise ValueError("unmatched assignment exposure")
    return "".join(drive(q.prompt, 2, q.answer[0]) for q in chain.from_iterable(rows))


@dataclass(frozen=True)
class Probe:
    name: str
    model: str
    cases: tuple
    drive_only: str = ""
    timing: str = ""
    donor: str = ""
    groups: str = ""
    states: bool = False
    native: str = ""

    def requests(self, world):
        if self.timing:
            return retrieval(world, self.cases, self.timing)
        return [Request(q.prompt) for q in self.cases]

    def fingerprint(self, world):
        return sha(self.drive_only + "".join(q.wire() for q in self.requests(world)))

    def measure(self, binary, world, files):
        result = run(binary, files[self.model], self.cases, requests=self.requests(world),
                     donor=files.get(self.donor), groups=self.groups,
                     prelude=self.drive_only, states=self.states)
        if not self.states:
            return result
        record, (first, _, _) = result
        targets = [ALPHABET.index(q.answer[0]) for q in self.cases]
        return dict(**record, margin=margins(first, targets).astype(float).tolist())

    def check(self, obs, engine, world, models):
        if (obs["sha256"] != models[self.model]["final"] or obs["engine"] != engine
                or obs["requests"] != self.fingerprint(world) or obs["opts"] != []
                or obs.get("donor", "") != (models[self.donor]["final"] if self.donor else "")
                or obs.get("groups", "") != self.groups or ("margin" in obs) != self.states):
            raise ValueError(f"unmatched assignment intervention {self.name}")
        raw = answers(obs, self.cases)
        if self.native:
            ref = models[self.native]["observations"]["A/test"][-1]
            if any(obs[k] != ref[k] for k in ("questions", "outputs")):
                raise ValueError(f"control differs from native graph {self.name}")
        if self.states:
            for q, response, v in zip(self.cases, raw, obs["margin"], strict=True):
                if not isfinite(v) or (v != 0 and (v > 0) != (response[0] == q.answer[0])):
                    raise ValueError("inconsistent signed assignment margin")


def instructions(block, world, models):
    """Controls at both B doses. Every request starts with a fresh evaluation session."""
    cases = panel(world, "A", "test")
    yield Probe("A", "A", cases, states=True, native="A")
    for name, plan in (("AB", block.plan), ("AB16", block.longer)):
        yield Probe(name, name, cases, native=name)
        yield Probe(f"drive/{name}", "A", cases,
                    drive_only=prelude(world, plan, models[name]), native="A")
        for group in GROUPS:
            yield Probe(f"{name}/{group}", name, cases, donor="A", groups=group,
                        native="A" if group == COMPLETE else "")
        yield Probe(f"{name}/sham", name, cases, donor=name, groups=COMPLETE, native=name)
        yield Probe(f"{name}/released", name, cases, native=name)
    for name in ("A", "AB", "AB16", "onlyB", "priorB"):
        for t in TIMES:
            yield Probe(f"{name}/{t}", name, cases, timing=t)
    for name in FINAL:
        yield Probe(f"repeated/{name}", name, final_names(world, domain(name), "test"))


def stages(base, extra, m):
    return {**{k: row[m] for k, row in base.items()}, "AB16": extra["AB"][m]}


def measure(folder, binary, block, world, models):
    graph = f"{world.seed}-{world.mapping}"
    files = {k: state(folder/graph, k)[0] for k in BRANCHES if k != "prior"}
    files["AB16"] = state(folder/"dose-16"/graph, "AB")[0]
    if any(digest(f) != models[k]["final"] for k, f in files.items()):
        raise ValueError("changed assignment model")
    return {p.name: p.measure(binary, world, files) for p in instructions(block, world, models)}


def verify(data, engine, block, world, models):
    seen = set()
    for probe in instructions(block, world, models):
        if probe.name in seen or probe.name not in data:
            raise ValueError("missing or duplicate frozen assignment probe")
        probe.check(data[probe.name], engine, world, models)
        seen.add(probe.name)
    if set(data) != seen:
        raise ValueError("unknown frozen assignment probe")
