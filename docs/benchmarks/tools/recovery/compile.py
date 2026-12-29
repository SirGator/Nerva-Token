"""Join the native results to the independent instruments by model, world and question."""

from dataclasses import asdict
from itertools import chain

from .assessment import retrieval_scores, returns, verify_retrieval
from .behavior import GROUPS, OPTIONS, SHARED, TIMING
from .confirmation import (BRANCHES, FULL, PLAN, SHORT_ARMS, TARGETS, acquired,
                           b_learned, lost, reached)
from .contrasts import variants
from .diagnostic_scores import margins
from .estimates import change, d1, savings, short_outcomes, trajectory
from .records import series
from .score import answers, paired, panel
from .tasks import WORLDS, World

FINAL = {"A", "AB", "onlyB", "priorB", "AB-A", "onlyB-A", "priorB-A",
         "continueA", "delayed", *SHORT_ARMS}
TAGS = {"signals", "robustness", "retrieval", "reconstruction", "final"}


def align(row, instruments):
    """Reject silent mixtures of comparable-looking tests, snapshots or incomplete branches."""
    if set(row) != set(BRANCHES) or set(instruments) != TAGS:
        raise ValueError("incomplete confirmation")
    verify_retrieval(instruments["retrieval"])
    for m in WORLDS:
        a = row["A"][m]
        for kind, pair in instruments.items():
            rec = pair[m]
            if (rec["world"] != a["world"] or rec["plan"] != asdict(PLAN)
                    or rec["split"] != "test" or rec["kind"] != kind):
                raise ValueError("wrong world or evaluation split")

        def test(name, domain="A", epoch=-1):
            return row[name][m]["observations"][domain + "/test"][epoch]

        native = instruments["retrieval"][m]["observations"]
        references = {
            "A": (test("A"), test("AB", "B", 0)),
            "AB": (test("AB"), test("AB", "B")),
            "initial": (test("A", epoch=0), test("onlyB", "B", 0)),
            "priorB": (test("priorB"), test("priorB", "B")),
            "onlyB": (test("onlyB"), test("onlyB", "B")),
        }
        if native.keys() != references.keys():
            raise ValueError("missing retrieval control")
        for key, (x, y) in references.items():
            expected = {"native", *SHARED}
            if key in ("A", "AB"):
                expected.update((*TIMING, *OPTIONS, *GROUPS, "released", "sham"))
                if key == "A":
                    expected.add("no-learning")
            value = native[key]["native"]
            if (set(native[key]) != expected or x["sha256"] != y["sha256"]
                    or value["sha256"] != x["sha256"] or value["outputs"] != x["outputs"] + y["outputs"]):
                raise ValueError("diagnostic native run differs from training")

        for key in ("C0", "A", "AB"):
            ref = test("A", epoch=0) if key == "C0" else test(key)
            obs = instruments["signals"][m]["observations"][key]["evaluation"]
            if any(obs[k] != ref[k] for k in ("sha256", "questions", "outputs")):
                raise ValueError("signal probe on wrong checkpoint")
            if key != "C0":
                base = instruments["robustness"][m]["results"][key]["observations"][0]
                if any(base[k] != native[key]["native"][k] for k in ("sha256", "questions", "outputs")):
                    raise ValueError("perturbation baseline mismatch")

        final = instruments["final"][m]["observations"]
        if set(final) != FINAL:
            raise ValueError("missing doubled-name check")
        for key, obs in final.items():
            domain = "new" if key.endswith("untrained") else "A"
            if obs["domain"] != domain or obs["sha256"] != row[key][m]["final"]:
                raise ValueError("wrong model or domain in doubled-name check")
        indirect = instruments["reconstruction"][m]["observations"]
        if set(indirect) != {"A", "AB", "AB-A", "priorB"}:
            raise ValueError("incomplete reconstruction")
        world = World(**a["world"])
        cases = variants(world, "test")
        for key, trial in indirect.items():
            if trial.keys() != cases.keys():
                raise ValueError("missing alternate prompt")
            for label, obs in trial.items():
                if obs["sha256"] != row[key][m]["final"]:
                    raise ValueError("wrong model in reconstruction")
                raw = answers(obs, cases[label])
                if label == "alias":
                    prompts = panel(world, "A", "test")
                    expected = [y for q,y in zip(prompts, answers(test(key), prompts), strict=True)
                                if q.kind == "alias"]
                    if raw != expected:
                        raise ValueError("alias probe differs from native answer")


def cross_domain(pair):
    """Score A/B combinations in both orders, including the requested side."""
    cases = {m: variants(World(**r["world"]), "test") for m, r in pair.items()}
    for stage in pair["12"]["observations"]:
        for label in ("cross-AB", "cross-BA"):
            rows = {}
            for m, rec in pair.items():
                obs = rec["observations"][stage][label]
                qs = cases[m][label]
                rows[m] = [("", qs, answers(obs, qs))]
            score = paired(rows)["rule"]
            left, right = (sum(hit for k, hit in score.items.items() if k[-1] % 2 == i)
                           for i in (0, 1))
            yield dict(source=stage, label=label, left=left, right=right,
                       total=len(score.items), complete=sum(score.groups.values()),
                       pairs=len(score.groups))


def compare(before, after):
    return {task: {u: change(getattr(s, u), getattr(after[task], u))
                   for u in ("items", "groups")} for task, s in before.items()}


def totals(scores):
    return {task: [sum(s.items.values()), len(s.items), sum(s.groups.values()), len(s.groups)]
            for task, s in scores.items()}


def measured_calls(data):
    if isinstance(data, dict):
        if "cpu_s" in data:
            yield data
        else:
            for value in data.values():
                yield from measured_calls(value)
    elif isinstance(data, list):
        for value in data:
            yield from measured_calls(value)


def costs(records, instruments):
    """Sum CPU seconds once per recorded subprocess. The host driver is separate."""
    training = [r for pair in records.values() for r in pair.values()]
    samples = [v for r in training for seq in r["observations"].values() for v in seq]
    work = list(chain([r["costs"] for r in training], *(r["freeze"] for r in training), samples))
    probes = list(measured_calls(instruments))
    return dict(training_runs=len(training), measurements=len(samples),
                cpu=sum(t["cpu_s"] for t in work),
                cpu_training=sum(t["costs"]["cpu_s"] for t in training),
                probe_runs=len(probes), cpu_probes=sum(t["cpu_s"] for t in probes),
                peak=max(t["peak_rss_kib"] for t in chain(work, probes)),
                **{k: sum(int(r["curve"][-1][k]) for r in training)
                   for k in ("update", "targets", "transitions")})

def summarize(row, instruments):
    align(row, instruments)
    train = {name: series(pair, next(k for k in pair["12"]["observations"]
                                    if k != "B/valid" and k.endswith("/valid")))
             for name, pair in row.items()}
    end = PLAN.epochs
    a, ab = train["AB"][0], train["AB"][end]
    test_a = series(row["AB"], "A/test")
    tests = {key: series(pair, "A/test")[end] for key, pair in row.items()
             if "A/test" in pair["12"]["observations"]}
    ca, cab = test_a[0], test_a[end]
    if ca != tests["A"] or cab != tests["AB"] or a != train["A"][end]:
        raise ValueError("discontinuous checkpoint scores")
    replay = retrieval_scores(instruments["retrieval"], "A", "no-learning")
    retention = d1(ca, cab, replay, margins(instruments["signals"]))
    time, short = short_outcomes(row, train)
    long = {name: {task: trajectory(row[name], train[name], task) for task in TARGETS}
            for name in (*FULL.values(), "continueA")}
    for branch in long.values():
        for task, obs in branch.items():
            obs.update(savings(long["A"][task], obs))
    statuses = {}
    b_ends, b_tests, b_learn = {}, {}, {}
    for key, pair in row.items():
        obs = pair["12"]["observations"]
        if "B/test" in obs:
            validation = series(pair, "B/valid")[end]
            b_ends[key] = totals(validation)
            b_tests[key] = series(pair, "B/test")[end]
            b_learn[key] = b_learned(validation)
        if "new/test" in obs:
            tests[key] = series(pair, "new/test")[end]
        if "prior/test" in obs:
            tests[key] = series(pair, "prior/test")[end]
    for k in TARGETS:
        statuses[k] = dict(start=reached(a[k], k), end=reached(ab[k], k),
                           loss=lost(a[k], ab[k], k), test=reached(cab[k], k))
    eligible = dict(acquired=acquired(a), learned_b=b_learn["AB"],
                    transfer=statuses["new-rule"]["test"], lost=statuses["new-rule"]["loss"])
    returns_a = {}
    for name in ("AB-A", "onlyB-A", "priorB-A", "continueA", "delayed", "AB-early-unseen",
                 "AB-early-old", "refresh", "refreshBlock"):
        returns_a[name] = {task: {u: returns(getattr(ca[task], u), getattr(cab[task], u),
                                           getattr(tests[name][task], u)) for u in ("items", "groups")}
                           for task in TARGETS}
    return dict(d1=retention, d2=time, eligible=eligible, statuses=statuses,
                short=short, long=long, costs=costs(row, instruments),
                tests={k: totals(t) for k, t in tests.items()},
                validation={k: [totals(t) for t in values.values()] for k, values in train.items()},
                b_ends=b_ends, b_learn=b_learn, b_tests={k: totals(t) for k, t in b_tests.items()},
                after={k: compare(ca, t) for k, t in tests.items()
                       if "A/test" in row[k]["12"]["observations"]},
                after_b={k: compare(b_tests["AB"], t) for k, t in b_tests.items()},
                interference=[compare(a, t) for t in train["AB"].values()],
                returns=returns_a, cross=list(cross_domain(instruments["reconstruction"])))
