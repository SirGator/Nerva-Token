"""Measure single-cell separation and final-step effects in the crossed location task."""
import argparse
from itertools import product
from pathlib import Path
import tempfile

import numpy as np

from direct_cell_recording import KEYS, STAGES, TEST, archives, load, read, sha, verify_predictions, write

GAPS = (.0001, .001, .01)
GROUPS = {0: "input", 2: "excitatory", 3: "inhibitory", 4: "output"}
REMOVALS = ("intact", "memory", "incoming", "base", "trace", "excitatory", "inhibitory",
            "separating", "remaining", "all")
SIGNS = np.array([1., -1., -1., 1.])


def contrast(x):
    """Signed coefficient along the diagonal. Shape is (square, corner, cell)."""
    return ((x[:, 0] - x[:, 1]) - (x[:, 2] - x[:, 3])) / 4.


def diagonal(x):
    return contrast(x)[:, None, :] * SIGNS[None, :, None]


def separation(x):
    """Gap of disjoint ranges, direction and threshold per order, plus joint gap."""
    a = x[:, (0, 3)]
    b = x[:, (1, 2)]
    lo, hi = np.minimum, np.maximum
    al, ah, bl, bh = a.min(1), a.max(1), b.min(1), b.max(1)
    reverse = np.arange(len(x)) ^ 1
    pos = al - bh
    neg = bl - ah
    gap = hi(pos, neg)
    threshold = np.where(pos > neg, (al + bh)/2., (bl + ah)/2.)
    transfers = np.where(pos > neg,
                         (al[reverse] > threshold) & (bh[reverse] < threshold),
                         (bl[reverse] > threshold) & (ah[reverse] < threshold))
    joint = hi(lo(al, al[reverse]) - hi(bh, bh[reverse]),
               lo(bl, bl[reverse]) - hi(ah, ah[reverse]))
    return gap, transfers, joint[::2]


def cells(meta, roles, states):
    for tick in range(10):
        x = states[:, :, tick]
        gap, transfer, joint = separation(x)
        magnitude = np.abs(contrast(x))
        for code, role in GROUPS.items():
            mask = roles == code
            d = magnitude[:, mask]
            for eps in GAPS:
                solves = gap[:, mask] >= eps
                both = joint[:, mask] >= eps
                yield dict(**meta, tick=tick, role=role, cells=int(mask.sum()), threshold=eps,
                           mean_abs_d=f"{d.mean():.12g}", max_abs_d=f"{d.max():.12g}",
                           single=solves.sum(), distinct=solves.any(0).sum(),
                           transfer=(solves & transfer[:, mask]).sum(), joint=both.sum(),
                           pairs=both.any(1).sum(), max_pairs=both.sum(0).max())


def decomposition(graph, before, signals):
    src, dst = graph["src"], graph["dst"]
    # This fixture has only inner-to-output contacts in the final transition.
    # Mask entire source groups, never individual corners of a square.
    def gather(x):
        return np.array([np.bincount(dst, row, minlength=109)
                         for row in x.reshape(-1, len(dst))]).reshape(24, 4, 109)

    selective = separation(before)[0] >= .001
    exc = graph["roles"][src] == 2
    if np.any(~exc & (graph["roles"][src] != 3)):
        raise ValueError("unexpected source type in the last projection")
    base, live = signals[..., 0], signals[..., 1]
    incoming = gather(live)
    memory = before[..., graph["ports"]] * graph["memory"]
    z = graph["bias"] + memory + incoming
    fixed = gather(base)
    positive = gather(live * exc)
    solved = gather(live * selective[:, None, src])
    return z, dict(intact=np.zeros_like(z), memory=memory, incoming=incoming,
                   base=fixed, trace=incoming-fixed, excitatory=positive,
                   inhibitory=incoming-positive, separating=solved, remaining=incoming-solved, all=z)


def winners(z):
    # Rust's max_by takes the last occurrence in a tie.
    return z.shape[-1] - 1 - np.argmax(z[..., ::-1], axis=-1)


def access(meta, graph, states, signals, y):
    """Count neurons with contacts to the two competing verbs in each square.

    A source with contacts to both is counted once. Opposing edge effects from
    the same source cancel before the magnitude and concentration are measured.
    """
    src, dst = graph["src"], graph["dst"]
    n = len(graph["roles"])
    x = states[:, :, -2]
    all_gaps = separation(x)[0]
    d = contrast(signals[..., 1])
    for square, targets in enumerate(y):
        a, b = targets[:2]
        weights = (dst == a).astype(float) - (dst == b)
        count = np.bincount(src, np.abs(weights), minlength=n)
        effect = np.bincount(src, weights*d[square], minlength=n)
        reached = count > 0
        ordered = np.sort(np.abs(effect))[::-1]
        magnitude = ordered.sum()
        half = np.searchsorted(np.cumsum(ordered), magnitude/2.)+1 if magnitude > 0 else 0
        for threshold in GAPS:
            strong = all_gaps[square] >= threshold
            internal = graph["roles"]//2 == 1
            separating = strong & internal
            yield dict(**meta, square=square, threshold=threshold, separating=separating.sum(),
                       connected=reached.sum(), connected_separating=(reached & separating).sum(),
                       contributors=(np.abs(effect) > 1e-12).sum(), half=half,
                       total=f"{effect.sum():.12g}", selected=f"{effect[separating].sum():.12g}",
                       absolute=f"{magnitude:.12g}", largest=f"{ordered[0]:.12g}",
                       absolute_selected=f"{np.abs(effect[separating]).sum():.12g}")


def scores(meta, graph, states, signals, y, predicted):
    z, terms = decomposition(graph, states[:, :, -2], signals)
    max_error = np.max(np.abs(np.tanh(z) - states[:, :, -1, :][..., graph["ports"]]))
    if max_error > 2e-5 or not np.array_equal(winners(z), predicted):
        raise ValueError(f"last step or winner mismatch, max deviation {max_error}")
    for arm, term in terms.items():
        adjusted = z - diagonal(term)
        logits = np.tanh(adjusted)/graph["temperature"]
        top = winners(logits)
        hits = top == y
        other = y[:, [1, 0, 3, 2]]
        row = np.arange(len(y))[:, None], np.arange(4)[None, :]
        margins = adjusted[*row, y] - adjusted[*row, other]
        nll = np.logaddexp.reduce(logits, axis=-1) - logits[*row, y]
        if arm == "all" and (np.max(np.abs(contrast(adjusted))) > 1e-12
                              or np.any((margins > 1e-12).all(1))):
            raise ValueError("an additive pair cannot reverse both rankings")
        if arm == "intact" and not np.array_equal(top, predicted):
            raise ValueError("tanh changed the ranking")
        yield dict(**meta, remove=arm, hits=hits.sum(), full=hits.all(1).sum(),
                   pair_strict=(margins > 1e-12).all(1).sum(),
                   changed=(top != predicted).sum(), lost=((predicted == y) & ~hits).sum(),
                   gained=((predicted != y) & hits).sum(), nll=f"{nll.mean():.12g}",
                   margin=f"{margins.mean():.12g}", max_error=f"{max_error:.12g}")


def analyze(recordings, directory):
    resources = read(recordings / "resources.tsv")
    expected = archives()
    if [(int(r["seed"]), r["arm"]) for r in resources] != list(KEYS):
        raise ValueError("expected six graphs in order")
    cell_rows, interventions, contacts = [], [], []
    for (seed, arm), r in zip(KEYS, resources):
        path = recordings / f"{seed}-{arm}.bin"
        if (r["sha256"] != expected[seed, arm] or int(r["bytes"]) != path.stat().st_size
                or sha(path) != r["raw_sha256"]):
            raise ValueError("incorrect graph or raw states")
        y, predicted = verify_predictions(path.with_suffix(".tsv"), (seed, arm))
        graph, states, signals = load(path)
        for k, stage in enumerate(STAGES):
            meta = dict(seed=seed, arm=arm, stage=stage)
            x = states[k].astype(float)
            cell_rows.extend(cells(meta, graph["roles"], x))
            contacts.extend(access(meta, graph, x, signals[k].astype(float), y[k]))
            interventions.extend(scores(meta, graph, x, signals[k].astype(float), y[k], predicted[k]))
    write(directory / "resources.tsv", resources)
    write(directory / "cells.tsv", cell_rows)
    write(directory / "projection.tsv", interventions)
    write(directory / "access.tsv", contacts)


def indexed(path, keys, expected):
    rows = read(path)
    items = {tuple(r[k] for k in keys): r for r in rows}
    if len(items) != len(rows) or set(items) != set(expected):
        raise ValueError(f"missing or repeated measurements in {path}")
    return items


def report(directory):
    graphs = archives()
    starts = [str(n) for n, _ in KEYS[::2]]
    plans = ("mixed", "gate27")
    runs = indexed(directory/"resources.tsv", ("seed", "arm"), product(starts, plans))
    table = indexed(directory/"cells.tsv", ("seed", "arm", "stage", "tick", "role", "threshold"),
                    product(starts, plans, STAGES, map(str, range(10)), GROUPS.values(), map(str, GAPS)))
    means = indexed(directory/"projection.tsv", ("seed", "arm", "stage", "remove"),
                    product(starts, plans, STAGES, REMOVALS))
    contacts = indexed(directory/"access.tsv", ("seed", "arm", "stage", "square", "threshold"),
                       product(starts, plans, STAGES, map(str, range(24)), map(str, GAPS)))
    references = {(r["seed"], r["arm"], r["stage"]): int(r["teacher1"]) for r in read(TEST/"results.tsv")}
    for (seed, arm), r in runs.items():
        if (r["sha256"] != graphs[int(seed), arm] or int(r["bytes"]) != 16019932
                or not float(r["elapsed_seconds"]) > 0 or int(r["peak_rss_kib"]) <= 0):
            raise ValueError("wrong resources or checkpoint")
    for (seed, arm, stage, tick, role, eps), r in table.items():
        size = dict(zip(GROUPS.values(), (109, 626, 156, 109)))[role]
        count, transfer, joint, distinct, pairs, best = (int(r[k]) for k in
                ("single", "transfer", "joint", "distinct", "pairs", "max_pairs"))
        mean_d, max_d = float(r["mean_abs_d"]), float(r["max_abs_d"])
        if (int(r["cells"]) != size or not 0 <= transfer <= count <= 24*size
                or not 0 <= distinct <= min(size, count) or not 0 <= 2*joint <= count
                or not 0 <= best <= pairs <= min(joint, 12) or not 0 <= mean_d <= max_d <= 1
                or (int(tick) <= 3 and (count or max_d)) or (count and max_d < float(eps)/2-1e-10)):
            raise ValueError(f"inconsistent cell count {r}")
    for (seed, arm, stage, term), r in means.items():
        hits, full, strict, lost, gained, changed = (int(r[k]) for k in
                ("hits", "full", "pair_strict", "lost", "gained", "changed"))
        orig = references[seed, arm, stage]
        if (not 0 <= full <= strict <= 24 or not 4*full <= hits <= 96
                or min(lost, gained) < 0 or hits != orig - lost + gained
                or not lost + gained <= changed <= 96 or not 0 <= float(r["max_error"]) <= 2e-5
                or not 0 <= float(r["nll"]) < np.inf or not np.isfinite(float(r["margin"]))
                or (term == "intact" and changed) or (term == "all" and
                    (strict or abs(float(r["margin"])) > 1e-12))
                or (term == "trace" and stage == "no-write" and changed)):
            raise ValueError(f"inconsistent intervention {r}")
    for s, plan, stage, eps in product(starts, plans, STAGES, map(str, GAPS)):
        rows = [contacts[s, plan, stage, str(i), eps] for i in range(24)]
        for r in rows:
            connected, separating, n, half = (int(r[k]) for k in
                    ("connected", "connected_separating", "contributors", "half"))
            total, one, selected = (float(r[k]) for k in ("absolute", "largest", "absolute_selected"))
            if (not 0 <= half <= n <= connected <= 782 or not 0 <= separating <= min(connected, int(r["separating"]))
                    or not 0 <= max(one, selected) <= total + 1e-10
                    or abs(float(r["total"])) > total + 1e-10 or abs(float(r["selected"])) > selected + 1e-10):
                raise ValueError(f"inconsistent source attribution {r}")
        if sum(int(r["separating"]) for r in rows) != sum(
                int(table[s, plan, stage, "8", role, eps]["single"]) for role in ("excitatory", "inhibitory")):
            raise ValueError("separation differs between analyses")
        for field, term in [("total", "incoming"), ("selected", "separating")]:
            if field == "selected" and eps != "0.001":
                continue
            difference = (float(means[s, plan, stage, "intact"]["margin"])
                          - float(means[s, plan, stage, term]["margin"]))
            if not np.isclose(np.mean([float(r[field]) for r in rows]), difference, atol=1e-10, rtol=0):
                raise ValueError("source effects do not recover the verb margin")
    print("seconds", sum(float(r["elapsed_seconds"]) for r in runs.values()),
          "peak KiB", max(int(r["peak_rss_kib"]) for r in runs.values()),
          "max error", max(float(r["max_error"]) for r in means.values()))
    for plan, stage in product(plans, STAGES):
        print(plan, stage)
        for role in GROUPS.values():
            counts = [[table[s, plan, stage, str(t), role, "0.001"] for s in starts] for t in range(10)]
            print(role, "per tick", *[sum(int(r["single"]) for r in rs) for rs in counts],
                  "joint at 8 and 9", *[sum(int(r["joint"]) for r in rs) for rs in counts[-2:]])
        for eps in map(str, GAPS):
            rows = [contacts[s, plan, stage, str(i), eps] for s in starts for i in range(24)]
            print(eps, "separating with access / total", *(sum(int(r[k]) for r in rows) for k in
                  ("connected_separating", "separating")), "fraction of absolute effect",
                  round(sum(float(r["absolute_selected"]) for r in rows)/sum(float(r["absolute"]) for r in rows), 7),
                  "median sources and half", *(np.median([int(r[k]) for r in rows]) for k in ("connected", "half")))
        for term in REMOVALS:
            rs = [means[s, plan, stage, term] for s in starts]
            print(term, "hits full strict lost gained", *(sum(int(r[k]) for r in rs) for k in
                  ("hits", "full", "pair_strict", "lost", "gained")),
                  "nll margin", *(f"{np.mean([float(r[k]) for r in rs]):.6f}" for k in ("nll", "margin")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--recordings", type=Path)
    source.add_argument("--report", type=Path)
    args = parser.parse_args()
    folder = args.report or Path(tempfile.mkdtemp(prefix="nv-selectivity-"))
    if args.recordings:
        print(folder, flush=True)
        analyze(args.recordings, folder)
    report(folder)
