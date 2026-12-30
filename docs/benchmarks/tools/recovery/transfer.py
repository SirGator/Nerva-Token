"""Cross the two held-out spelling lists without changing topics, targets or training."""
from functools import lru_cache
from itertools import product

from .confirmation import FULL, SHORT_ARMS, reached
from .estimates import change, trajectory
from .score import answers, paired
from .tasks import Case, LETTERS, WORLDS
from .variables import Program

MAIN_ARMS = ("A", "AB", *SHORT_ARMS, "AB-A", "onlyB-A", "priorB-A", "continueA", "delayed")
ASSIGNMENT_ARMS = ("A", "AB", *SHORT_ARMS, "AB16")


def domain(arm):
    return "new" if arm.endswith("-untrained") else "A"


@lru_cache(maxsize=128)
def crossed(w, topic):
    if topic not in ("A", "new"):
        raise ValueError("use a trained or withheld assignment")
    regular = w.rosters["test"]
    doubled = tuple(c*2 for c in LETTERS)
    earlier = {name for split, names in w.rosters.items() if split != "test" for name in names}
    if (len(set(regular + doubled)) != 16 or not set(regular + doubled).isdisjoint(earlier)
            or any(x[0] == x[1] for x in regular)):
        raise ValueError("overlapping validation, training or transfer names")
    cases = []
    for a, b in product(regular, doubled):
        for left, right in ((a, b), (b, a)):
            for idx, (i, j, side) in enumerate(product(range(2), repeat=3)):
                x, y = w.cues(topic)[i], w.cues(topic)[j]
                name, op = (left, right)[side], w.marks[1]
                if isinstance(w, Program):
                    text = f"{left}={x}|{right}={y}|{name}{op}"
                else:
                    text = f"{left}{x}|{right}{y}{op}{name}"
                answer = w.targets(topic)[(i, j)[side]] + "."
                if w.solve(text, topic) != answer:
                    raise ValueError("invalid assignment in mixed transfer test")
                cases.append(Case("rule", left, right, idx, text, answer))
    if len(cases) != 1024 or len({q.prompt for q in cases}) != 1024:
        raise ValueError("incomplete or duplicated transfer test")
    return tuple(cases)


def series(worlds, observations, topic):
    cases = {m:crossed(worlds[m], topic) for m in WORLDS}
    track = {}
    for epoch, values in enumerate(zip(*(observations[m] for m in WORLDS), strict=True)):
        if any(v["epoch"] != epoch for v in values):
            raise ValueError("unordered mixed transfer checkpoints")
        by_world = {m:[("new-", cases[m], answers(v, cases[m]))]
                    for m, v in zip(WORLDS, values, strict=True)}
        track[epoch] = paired(by_world)
    return track


def by_name(score):
    """Report each of the four equally frequent name type × queried position cells."""
    counts = {k:[0, 0] for k in ("plain_left", "plain_right", "double_left", "double_right")}
    for (_, x, y, i), hit in score.items.items():
        name = (x, y)[i % 2]
        group = ("double" if name[0] == name[1] else "plain") + ("_right" if i % 2 else "_left")
        counts[group][0] += int(hit)
        counts[group][1] += 1
    if any(n != 512 for _, n in counts.values()):
        raise ValueError("unbalanced name types or queried positions")
    return counts


def validate_pair(validation, transfer):
    """Only validation determines where to look. A censored time never selects a pair."""
    if validation["exposures"] != transfer["exposures"]:
        raise ValueError("different observation grids")
    i = validation["first_epoch"]
    if i is None:
        if validation["observed"]:
            raise ValueError("missing first observation time")
        return dict(first=None, next=None, both=None, durable=None)
    if (not validation["observed"] or not 0 <= i < len(transfer["exposures"])-1
            or validation["examples"] != validation["exposures"][i]):
        raise ValueError("invalid validation time")
    a, b = transfer["hits"][i:i+2]
    return dict(first=a, next=b, both=a and b, durable=a and b and transfer["hits"][-1])


def summarize_arm(pair, track, validation=None):
    task = "new-rule"
    result = trajectory(pair, track, task)
    first, last = track[0][task], track[len(track)-1][task]
    result.update(hits=[reached(t[task], task) for t in track.values()],
                  first_by_name=by_name(first), last_by_name=by_name(last),
                  items=change(first.items, last.items), transitions=change(first.groups, last.groups))
    if validation is not None:
        result["validation"] = {k:validation[k] for k in ("first_epoch", "observed", "examples")}
        result["at_validation"] = validate_pair(validation, result)
    return result


def compare_times(outcomes):
    """Compare old versus novel codes at equal exposure, and both prehistories."""
    by_source = {}
    for src in FULL:
        old, novel = (outcomes[f"{src}-early-{k}"] for k in ("unseen", "untrained"))
        if old["exposures"] != novel["exposures"]:
            raise ValueError("incompatible transfer schedules")
        by_source[src] = novel["examples"] - old["examples"]
    return dict(by_source=by_source, wait=by_source["AB"]-by_source["priorB"])
