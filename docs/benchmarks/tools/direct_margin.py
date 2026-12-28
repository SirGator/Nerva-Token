"""Decompose the two-verb margin and test transfer of the leading two source cells."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path
import tempfile

import numpy as np

from direct_cell_recording import KEYS, ROOT, STAGES, load, read, sha, verify_predictions, write
from direct_selectivity import contrast, decomposition, indexed, winners

PRIOR = ROOT / "direct-binding-selectivity"
CASES = ("direction", "spread", "offset", "competitor", "complete")
POLICIES = ("same", "opposite", "strength", "random")


def separate(v, complete):
    a, b, c, d = v
    mu = (a+b+c+d)/4.
    effect = (a-b-c+d)/4.
    spread = (abs(a-d)+abs(b-c))/4.
    cost = max(abs(a-d)/2.-mu, abs(b-c)/2.+mu)
    if (abs(min(a, -b, -c, d) - effect + cost) > 1e-12
            or abs((min(a, d)-max(b, c))/2. - effect + spread) > 1e-12):
        raise ValueError("the current margin does not match the analytic expression")
    case = next((name for name, bound in zip(CASES, (0., spread, cost)) if effect <= bound),
                "complete" if complete else "competitor")
    if complete and case != "complete":
        raise ValueError("a reported success lacks strict verb separation")
    return case, effect, spread, cost


def strongest(importance, candidate):
    return candidate[np.argsort(-importance[candidate], kind="stable")[:2]]


def interventions(values, other, strength, connected, effect, cost, rng):
    ids = np.flatnonzero(connected)
    if len(ids) < 2:
        raise ValueError("fewer than two candidate sources")
    leading = strongest(np.abs(values), ids)
    controls = {
        "same": leading[None, :],
        "opposite": strongest(np.abs(other), ids)[None, :],
        "strength": strongest(strength, ids)[None, :],
        "random": np.array([rng.choice(ids, 2, replace=False) for _ in range(32)]),
    }
    result = {}
    for method, samples in controls.items():
        drop = values[samples].sum(1)
        result[method + "_overlap"] = np.isin(samples, leading).sum(1).mean()
        result[method + "_loss"] = drop.mean()
        result[method + "_solved"] = (effect - drop > cost).mean()
    return result


def trials(meta, graph, x, signals, y, predictions, rng):
    z, terms = decomposition(graph, x[:, :, -2], signals)
    if not np.array_equal(winners(z), predictions):
        raise ValueError("decision mismatch")
    src, dst = graph["src"], graph["dst"]
    live = signals[..., 1]
    d = contrast(live)
    current = contrast(terms["incoming"])
    for i, labels in enumerate(y):
        a, b = labels[:2]
        weights = (dst == a).astype(float) - (dst == b)
        n = len(graph["roles"])

        def by_source(edge):
            return np.bincount(src, weights*edge, minlength=n)

        connected = np.bincount(src, np.abs(weights), minlength=n) > 0
        values = by_source(d[i])
        other = by_source(d[i ^ 1])
        strength = np.bincount(src, np.abs(weights)*np.abs(live[i ^ 1]).mean(0), minlength=n)
        if abs(values.sum() - (current[i, a] - current[i, b])) > 1e-12:
            raise ValueError("incoming mixed effects do not sum to the gap")
        v = z[i, :, a] - z[i, :, b]
        case, effect, spread, cost = separate(v, np.array_equal(predictions[i], labels))
        changes = interventions(values, other, strength, connected, effect, cost, rng)
        yield dict(**meta, square=i, case=case, **dict(zip("abcd", v)),
                   effect=effect, spread=spread, cost=cost, incoming=values.sum(), **changes)


def analyze(recordings, directory):
    resources = read(PRIOR / "resources.tsv")
    rng = np.random.default_rng(14911)
    rows = []
    for (seed, arm), r in zip(KEYS, resources, strict=True):
        path = recordings / f"{seed}-{arm}.bin"
        if r["raw_sha256"] != sha(path) or (int(r["seed"]), r["arm"]) != (seed, arm):
            raise ValueError("expected the original observed trajectories")
        y, predicted = verify_predictions(path.with_suffix(".tsv"), (seed, arm))
        graph, states, signals = load(path)
        for k, stage in enumerate(STAGES):
            meta = dict(seed=seed, arm=arm, stage=stage)
            rows.extend(trials(meta, graph, states[k].astype(float),
                               signals[k].astype(float), y[k], predicted[k], rng))
    write(directory / "margins.tsv", rows)


def report(directory):
    starts = [str(n) for n, _ in KEYS[::2]]
    plans = ("mixed", "gate27")
    rows = indexed(directory/"margins.tsv", ("seed", "arm", "stage", "square"),
                   product(starts, plans, STAGES, map(str, range(24))))
    intact = {(r["seed"], r["arm"], r["stage"]): r for r in read(PRIOR/"projection.tsv")
              if r["remove"] == "intact"}
    previous = indexed(PRIOR/"access.tsv", ("seed", "arm", "stage", "square", "threshold"),
                       product(starts, plans, STAGES, map(str, range(24)), ("0.0001", "0.001", "0.01")))
    for key, r in rows.items():
        case, effect, spread, cost = separate([float(r[k]) for k in "abcd"], r["case"] == "complete")
        reference = previous[(*key, "0.001")]
        if (case != r["case"] or not np.allclose([effect, spread, cost, float(reference["total"])],
                [float(r[k]) for k in ("effect", "spread", "cost", "incoming")], atol=1e-10, rtol=0)):
            raise ValueError("margin changed")
        for method in POLICIES:
            solved, overlap, loss = [float(r[method+"_"+k]) for k in ("solved", "overlap", "loss")]
            if (not 0 <= solved <= 1 or not 0 <= overlap <= 2 or not np.isfinite(loss)
                    or abs(loss) > float(reference["absolute"])+1e-10
                    or (method == "same" and overlap != 2)
                    or (method != "random" and (solved != int(effect - loss > cost) or not overlap.is_integer()))
                    or (method == "random" and not all((32*x).is_integer() for x in [solved, overlap]))):
                raise ValueError(f"invalid two-source sample {key} {method}")
    for arm, stage in product(plans, STAGES):
        group = []
        for seed in starts:
            sample = [rows[seed, arm, stage, str(i)] for i in range(24)]
            x = intact[seed, arm, stage]
            if (sum(r["case"] == "complete" for r in sample) != int(x["full"])
                    or sum(r["case"] in CASES[-2:] for r in sample) != int(x["pair_strict"])
                    or abs(np.mean([float(r["effect"]) for r in sample]) - float(x["margin"])) > 1e-10):
                raise ValueError("unadjusted decisions do not reproduce the original run")
            group += sample
        print(arm, stage, Counter(r["case"] for r in group))
        print("D F K", *[round(np.mean([float(r[k]) for r in group]), 6).item()
                          for k in ("effect", "spread", "cost")])
        for method in POLICIES:
            print(method, "common / 144, mean loss, retained / 72",
                  *[f"{sum(float(r[method+'_'+k]) for r in group)/n:.6f}"
                    for k, n in (("overlap", 1), ("loss", 72), ("solved", 1))])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--recordings", type=Path)
    source.add_argument("--report", type=Path)
    args = parser.parse_args()
    folder = args.report or Path(tempfile.mkdtemp(prefix="nv-margins-"))
    if args.recordings:
        print(folder, flush=True)
        analyze(args.recordings, folder)
    report(folder)
