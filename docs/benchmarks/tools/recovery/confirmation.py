"""Fixed primary comparisons for the independent paired experiment. See the protocol in NERVA."""
from dataclasses import dataclass
from .history import Plan, SHORT, grid
from .metrics import area, time_to_goal, transitions
from .records import series
from .schedule import BATCH

SEEDS = tuple(range(18440, 18464))
PLAN = Plan(style="late", passes=48, b_passes=8, epochs=16, rotate=True, b_mode="reset")
SOURCES = ("AB", "priorB", "onlyB", "fresh")
SHORT_ARMS = tuple(f"{src}-early-{task}" for src in SOURCES for task in SHORT)
FULL = {"fresh": "A", "AB": "AB-A", "priorB": "priorB-A", "onlyB": "onlyB-A"}
HISTORY = ("A", "AB", "onlyB", "prior", "priorB")
OTHERS = ("otherMode", "AA", "outside", "flipF", "flipR", "refresh", "refreshBlock")
BRANCHES = (HISTORY + SHORT_ARMS + ("AB-A", "onlyB-A", "priorB-A", "continueA", "delayed")
            + OTHERS)
TARGETS = {"fact": (0.90, 0.25), "rule": (0.90, 0.25), "new-rule": (0.90, 0.25),
           "alias": (0.85, 0.10), "new-alias": (0.85, 0.10)}


def reached(scores, task):
    item, group = TARGETS[task]
    return scores.mean(individual=True) >= item and scores.mean() >= group


def acquired(scores):
    return all(reached(scores[k], k) for k in ("fact", "rule", "new-rule"))


def b_learned(scores):
    return (all(scores[k].mean(individual=True) >= 0.85 for k in ("fact","rule","new-rule"))
            and scores["new-rule"].mean() >= 0.10)


def lost(a, b, task="new-rule"):
    return (reached(a,task) and not reached(b,task)
            and a.mean() - b.mean() >= 0.20)


@dataclass
class Duration:
    examples: int
    observed: bool
    horizon: int
    start: float
    end: float
    groups: float
    auc: float
    group_auc: float
    first_epoch: int | None


def learn(pair, task, *, track=None):
    run = pair["12"]
    lesson = run["arm"]["lesson"]
    domain = "new" if lesson in ("new", "untrained", "early-untrained") else "A"
    if track is None:
        track = series(pair,domain + "/valid")
    updates = int(run["curve"][-1]["update"])
    points = grid(lesson, updates, run["plan_spec"]["epochs"])
    if list(track) != list(range(len(points))):
        raise ValueError("incomplete learning curve")
    steps = [t * BATCH for t in points]
    scores = [row[task] for row in track.values()]
    items = [(t, y.mean(individual=True)) for t,y in zip(steps,scores,strict=True)]
    groups = [(t, y.mean()) for t,y in zip(steps,scores,strict=True)]
    t, ok = time_to_goal([(t,int(reached(y,task))) for t,y in zip(steps,scores,strict=True)],1)
    return Duration(t,ok,steps[-2],items[0][1],items[-1][1],groups[-1][1],area(items),
                    area(groups),steps.index(t) if ok else None)


def difference(before, after, unit="items", *, jointly=False):
    a,b = [{k: getattr(row[k],unit) for k in ("fact","rule")} for row in (before,after)]
    restrict = None
    if jointly:
        restrict = {j for j in a["fact"] if a["fact"][j] and a["rule"][j]}
    rates = [transitions(a[k],b[k],restrict=restrict).retention for k in ("fact","rule")]
    return None if None in rates else rates[1] - rates[0]


def specificity(durations):
    """Positive if the time saved on A versus a new mapping exceeds the prior-UV control."""
    def contrast(src):
        new, old = [durations[src, k] for k in ("untrained","unseen")]
        if new.horizon != old.horizon:
            raise ValueError("mismatched horizon")
        return new.examples - old.examples
    return contrast("AB") - contrast("priorB")
