"""Independently seeded replication on the assignment grammar.

The single engineering run has a shorter A lesson. Its seed and plan are
both rejected by the study reader. Endpoints and groups match the first
grammar, including the unequal last interval of the short learning curves.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from itertools import product

from assistant_run import digest
import dialog_roles
from .confirmation import HISTORY, SHORT_ARMS
from .experiment import VERSION, run_graph
from .tasks import WORLDS
from .variable_records import read_block
from .variables import VariablePlan
from recovery_variables import PLAN
from recovery_variables_dose import import_parent

SEEDS = tuple(range(18720, 18744))
FIRST = SEEDS[::3]
PRACTICE = 18704
BRANCHES = HISTORY + SHORT_ARMS + ("refresh", "refreshBlock")
LONGER = ("AB",)


@dataclass(frozen=True)
class Block:
    start: int

    def __post_init__(self):
        if self.start not in (*FIRST, PRACTICE):
            raise ValueError("unassigned block of variable programs")

    @property
    def seeds(self):
        return (PRACTICE,) if self.start == PRACTICE else tuple(range(self.start, self.start+3))

    @property
    def plan(self) -> VariablePlan:
        return replace(PLAN, passes=8) if self.start == PRACTICE else PLAN

    @property
    def longer(self):
        return replace(self.plan, b_passes=16)

    def file(self, folder, kind):
        return folder / f"{kind}-{self.start}.json.gz"


def record(path, root, binary, plan, seeds, names, jobs, parent=None):
    """One writer per stage. Restart checks all saved fingerprints in run_graph."""
    if path.exists():
        return
    with ThreadPoolExecutor(jobs) as pool:
        tasks = [pool.submit(run_graph, root, binary, plan, s, m, names, True)
                 for s, m in product(seeds, WORLDS)]
        runs = [task.result() for task in tasks]
    trial = dict(version=VERSION, plan=asdict(plan), seeds=seeds, arms=names, test=True, runs=runs)
    if parent is not None:
        trial["parent"] = digest(parent)
    dialog_roles.write(path, trial)


def verify_pair(short, longer):
    """Both B doses must start at the very same A model including actual raw responses."""
    for key, branch in short.items():
        for m in WORLDS:
            x, y = branch["AB"][m], longer[key]["AB"][m]
            for label, sample in x["observations"].items():
                a, b = sample[0], y["observations"][label][0]
                if any(a[k] != b[k] for k in ("questions", "outputs", "sha256", "epoch")):
                    raise ValueError("different answers at the start of B")
            if x["source"] != y["source"] or x["engine"] != y["engine"]:
                raise ValueError("different source for the B doses")


def read_pair(folder, block, *, deep=False, binary=None, jobs=1):
    """Read both archives or run missing stages. Long B starts from A, never from AB."""
    base, extra = [block.file(folder, tag) for tag in ("assign", "longer")]
    if binary:
        record(base, folder, binary, block.plan, block.seeds, BRANCHES, jobs)
    short = read_block(base, block.plan, block.seeds, BRANCHES, test=True, deep=deep)
    if binary:
        if digest(binary) != short[block.start]["A"]["12"]["engine"]:
            raise ValueError("use the original training binary")
        root = folder / "dose-16"
        if not extra.exists():
            for seed, m in product(block.seeds, WORLDS):
                graph = f"{seed}-{m}"
                import_parent(folder/graph/"A", root/graph/"A", short[seed]["A"][m])
            record(extra, root, binary, block.longer, block.seeds, LONGER, jobs, base)
    if dialog_roles.read(extra)["parent"] != digest(base):
        raise ValueError("different parent archive")
    later = read_block(extra, block.longer, block.seeds, LONGER, test=True, deep=deep, parents=short)
    verify_pair(short, later)
    return short, later
