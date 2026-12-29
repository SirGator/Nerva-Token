"""Prespecified contrasts. All computations here operate on a single paired start."""

from dataclasses import asdict
from math import isfinite

from .confirmation import SOURCES, difference, learn, specificity
from .history import SHORT, grid
from .metrics import time_to_goal, transitions
from .schedule import BATCH


def change(before, after, *, restrict=None):
    """Match observation IDs, also when the set of previously correct cases is empty."""
    t = transitions(before, after, restrict=restrict)
    return dict(**asdict(t), before=t.before, after=t.after, total=t.total, rate=t.retention)


def d1(before, after, replay, margins):
    """Use separate risk sets for the primary effect and common ones for sensitivity."""
    for task in ("fact", "rule"):
        if (before[task] != replay[task]
                or margins[task].keys() != before[task].items.keys()
                or not all(map(isfinite, margins[task].values()))):
            raise ValueError("unmatched replay or first-token margins")
    contrasts = {}
    for unit in ("items", "groups"):
        for joint in (False, True):
            raw = difference(before, after, unit, jointly=joint)
            neutral = difference(before, replay, unit, jointly=joint)
            if (raw is None) != (neutral is None) or neutral not in (0, None):
                raise ValueError("inconsistent no-update control")
            key = unit + ("_joint" if joint else "")
            contrasts[key] = None if raw is None else raw - neutral

    bins = {key: set() for key in ("higher_fact", "within_half", "higher_rule")}
    for key, correct in before["fact"].items.items():
        if correct and before["rule"].items[key]:
            gap = margins["rule"][key] - margins["fact"][key]
            bins["higher_fact" if gap < -0.5 else "higher_rule" if gap > 0.5
                 else "within_half"].add(key)
    strata = {}
    for label, keys in bins.items():
        f, r = (change(before[t].items, after[t].items, restrict=keys)
                for t in ("fact", "rule"))
        strata[label] = dict(n=len(keys), fact=f["retained"], rule=r["retained"],
                             difference=None if not keys else r["rate"] - f["rate"])
    return dict(**contrasts, strata=strata)


def trajectory(pair, track, task):
    """Full and alternative goals use the same irregular grid and confirmation requirement."""
    duration = learn(pair, task, track=track)
    run = pair["12"]
    ticks = grid(run["arm"]["lesson"], int(run["curve"][-1]["update"]), run["plan_spec"]["epochs"])
    curves = dict(items=[x[task].mean(individual=True) for x in track.values()],
                  groups=[x[task].mean() for x in track.values()])
    exposures = [t * BATCH for t in ticks]
    sensitivity = {}
    for unit, target in (("items", 0.90), ("groups", 0.50)):
        t, hit = time_to_goal(list(zip(exposures, curves[unit], strict=True)), target)
        sensitivity[unit] = dict(examples=t, observed=hit)
    return dict(**asdict(duration), group_start=curves["groups"][0],
                gain=duration.auc - duration.start, group_gain=duration.group_auc - curves["groups"][0],
                exposures=exposures, curves=curves, sensitivity=sensitivity)


def savings(fresh, trained):
    """Bounded waiting-time contrast, with a relative value only for two observed times."""
    if fresh["horizon"] != trained["horizon"]:
        raise ValueError("different observation horizons")
    diff = fresh["examples"] - trained["examples"]
    both = fresh["observed"] and trained["observed"]
    return dict(saved=diff, both=both,
                relative=diff / fresh["examples"] if both and fresh["examples"] > 0 else None)


def d2(curves):
    """Specificity for new names, with both prehistories and the fresh and B-only baselines."""
    by_source = {}
    for src in SOURCES:
        old, novel = (curves[src, task] for task in ("unseen", "untrained"))
        if old["exposures"] != novel["exposures"]:
            raise ValueError("different observation times")
        record = dict(wait=savings(novel, old)["saved"],
                      start=old["start"] - novel["start"],
                      group_start=old["group_start"] - novel["group_start"],
                      gain=old["gain"] - novel["gain"],
                      group_gain=old["group_gain"] - novel["group_gain"])
        for unit in ("items", "groups"):
            record[unit] = (novel["sensitivity"][unit]["examples"]
                            - old["sensitivity"][unit]["examples"])
        by_source[src] = record
    a, b = by_source["AB"], by_source["priorB"]
    contrasts = {key: a[key] - b[key] for key in a}
    matched = {key: all(abs(row[key]) <= 0.05 + 1e-12 for row in (a, b))
               for key in ("start", "group_start")}
    return dict(**contrasts, matched=matched, by_source=by_source)


def short_outcomes(pairs, tracks):
    results = {}
    durations = {}
    for src in SOURCES:
        for lesson in SHORT:
            name = f"{src}-early-{lesson}"
            results[src, lesson] = trajectory(pairs[name], tracks[name], "new-rule")
            durations[src, lesson] = learn(pairs[name], "new-rule", track=tracks[name])
    contrast = d2(results)
    if specificity(durations) != contrast["wait"]:
        raise ValueError("inconsistent primary contrast")
    histories = {}
    for src in SOURCES:
        histories[src] = {
            k: dict(**results[src, k], **savings(results["fresh", k], results[src, k]))
            for k in SHORT
        }
    return contrast, histories
