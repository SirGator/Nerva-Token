"""Pair the two learned programs and apply the retention contrasts unchanged."""
from .assessment import returns
from .assignment_probes import domain
from .compile import compare, costs, totals
from .confirmation import TARGETS, acquired, b_learned, lost, reached
from .contrasts import final_names
from .estimates import d1, short_outcomes
from .patterns import components, matched_groups, pattern_changes, responses
from .score import answers, paired, panel, split_panel
from .tasks import WORLDS
from .variable_records import series
from .variables import Program


def diagnostic(worlds, probes, label):
    parts = {}
    for m in WORLDS:
        obs = probes[m][label]
        w = worlds[m]
        if label.startswith("repeated/"):
            cases = final_names(w, domain(label.split("/")[1]), "test")
            parts[m] = [("new-", cases, answers(obs, cases))]
        else:
            parts[m] = split_panel(w, "A", "test", obs)
    return paired(parts)


def signed(worlds, probes):
    margins = {"fact": {}, "rule": {}}
    for m in WORLDS:
        cases = panel(worlds[m], "A", "test")
        width = 24 * len(worlds[m].pairs("A", "test"))
        for j, (q, v) in enumerate(zip(cases, probes[m]["A"]["margin"], strict=True)):
            if j < width and q.kind in margins:
                margins[q.kind][m, q.left, q.right, q.index] = v
    return margins


def details(before, after, raw, later):
    detail = {}
    data = responses(later, world_type=Program)
    for task in before:
        row = matched_groups(before[task], after[task])
        row["components"] = components(raw[task], data[task])
        if task in ("rule", "new-rule"):
            row["contrasts"] = pattern_changes(before[task], after[task])
        detail[task] = row
    return detail


def status(a, ab, test, b):
    flags = {k:dict(start=reached(a[k], k), end=reached(ab[k], k),
                    loss=lost(a[k], ab[k], k), test=reached(test[k], k)) for k in TARGETS}
    new = flags["new-rule"]
    return dict(acquired=acquired(a), learned_b=b_learned(b),
                transfer=new["test"], lost=new["loss"]), flags


def controls(before, after, final):
    return {task:{unit:returns(getattr(before[task], unit), getattr(after[task], unit),
                              getattr(final[task], unit)) for unit in ("items", "groups")}
            for task in TARGETS}


def summarize(block, short, longer, probes):
    stages = dict(short, AB16=longer["AB"])
    end = block.plan.epochs
    worlds = {m:Program(**short["A"][m]["world"]) for m in WORLDS}
    track = {k:series(pair, domain(k)+"/valid") for k, pair in stages.items()}
    tests = {k:series(pair, domain(k)+"/test")[end] for k, pair in stages.items()}
    b = {k:series(pair, "B/valid")[end] for k, pair in stages.items()
         if "B/valid" in pair["12"]["observations"]}
    bt = {k:series(stages[k], "B/test")[end] for k in b}
    a, ca = track["A"][end], tests["A"]
    raw = responses(stages["A"], world_type=Program)
    result = {}
    margins = signed(worlds, probes)
    for name in ("AB", "AB16"):
        replay = diagnostic(worlds, probes, "drive/"+name)
        if (replay != ca or track[name][0] != a or series(stages[name], "A/test")[0] != ca
                or diagnostic(worlds, probes, name) != tests[name]):
            raise ValueError("unexpected discontinuity in assignment series")
        eligible, flags = status(a, track[name][end], tests[name], b[name])
        result[name] = dict(d1=d1(ca, tests[name], replay, margins),
                            eligible=eligible, statuses=flags)
    time, short_times = short_outcomes(short, track)
    original, repeated, rescued = {}, {}, {}
    for label in probes["12"]:
        current = diagnostic(worlds, probes, label)
        if label.startswith("repeated/"):
            repeated[label.split("/")[1]] = totals(current)
        else:
            original[label] = totals(current)
            key = label.split("/")[0]
            if key in ("AB", "AB16") and "/" in label:
                rescued[label] = controls(ca, tests[key], current)
    return dict(**result["AB"], longer=result["AB16"], d2=time, short=short_times,
                tests={k:totals(t) for k, t in tests.items()},
                validation={k:[totals(t) for t in values.values()] for k, values in track.items()},
                b_ends={k:totals(t) for k, t in b.items()}, b_tests={k:totals(t) for k, t in bt.items()},
                b_learn={k:b_learned(t) for k, t in b.items()},
                after={k:compare(ca, t) for k, t in tests.items() if domain(k) == "A"},
                after_b={k:compare(bt["AB"], t) for k, t in bt.items()},
                patterns={k:details(ca, tests[k], raw, stages[k])
                          for k in ("AB", "AB16", "refresh", "refreshBlock", "AB-early-unseen")},
                probes=original, repeated=repeated, rescued=rescued, costs=costs(stages, probes))
