"""Audit H107 against H104 and compare resting penalties within each graph."""
import csv
from itertools import product
from statistics import mean

from h104_token import ARMS, CASES, COLUMNS, COUNTS, ROOT, STAGES, read

WEIGHTS = {0.1: "h104-token.tsv", 0.4: "h104-token-strong.tsv"}
HEADER = ["weight", "strength"] + COLUMNS + ["raw_hits", "tied"]
FIELDS = ["raw_hits", "hits", "tied", "contexts", "centered_hits", "strong", "shift_hits"]
MEANS = ["nll", "mean_delta", "quiet_span"]


def audit(filename, strengths, arms, reference):
    rows = {}
    with (ROOT / filename).open(encoding="ascii", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t")
        assert next(reader) == HEADER
        for line in reader:
            d = dict(zip(HEADER, line, strict=True))
            w, strength = float(d["weight"]), int(d["strength"])
            case = int(d["seed"]), int(d["rotation"])
            arm, stage = d["arm"], d["stage"]
            key = w, strength, arm, case, stage
            assert key not in rows
            ref = reference[w][case, arm, stage]
            r = {k: (int if k in COUNTS else float)(d[k]) for k in ref}
            if strength == 0 or stage != "Trained":
                assert r == ref, key
            assert all(ref[k] == r[k] for k in COLUMNS[3:5] + COLUMNS[6:9])
            assert all(0 <= r[k] <= 8 for k in COUNTS)
            r.update(raw_hits=int(d["raw_hits"]), tied=int(d["tied"]))
            assert r["hits"] <= r["raw_hits"] <= r["hits"] + r["tied"] <= 8
            assert r["hits"] + r["shift_hits"] + r["tied"] <= 8
            assert 0 <= r["nll"] <= 20 and 0 <= r["quiet_span"] <= 2
            assert -2 <= r["min_delta"] <= r["mean_delta"] <= 2
            rows[key] = r
    assert set(rows) == set(product(WEIGHTS, strengths, arms, CASES, STAGES))
    return rows


def summary(data, w, strength, arm, seed=None):
    rows = [data[w, strength, arm, c, "Trained"] for c in CASES if seed is None or c[0] == seed]
    return ({k: sum(r[k] for r in rows) for k in FIELDS}
            | {k: mean(r[k] for r in rows) for k in MEANS})


def passed(now, base):
    return (now["raw_hits"] - base["raw_hits"] >= 8
            and now["quiet_span"] < base["quiet_span"]
            and now["contexts"] >= base["contexts"]
            and now["centered_hits"] >= base["centered_hits"])


if __name__ == "__main__":
    ref = {w: read(path) for w, path in WEIGHTS.items()}
    data = audit("h107-token.tsv", (0, 2, 16), ARMS, ref)
    data.update(audit("h107-token-extra.tsv", (4, 8), ("Paired",), ref))
    print("weight", "arm", "strength", *FIELDS, *MEANS, "gain_pp", "delta_nll", sep="\t")
    for w, arm in product(WEIGHTS, ARMS):
        base = summary(data, w, 0, arm)
        for strength in ((0, 2, 4, 8, 16) if arm == "Paired" else (0, 2, 16)):
            r = summary(data, w, strength, arm)
            print(w, arm, strength, *(r[k] for k in FIELDS), *(f"{r[k]:.7f}" for k in MEANS),
                  f"{(r['raw_hits'] - base['raw_hits']) * 100 / 192:.3f}",
                  f"{r['nll'] - base['nll']:.6f}", sep="\t")
    print("weight", "strength", "gains_13501_13502_13503", "graphs_passing", sep="\t")
    for w, strength in product(WEIGHTS, (2, 16)):
        pairs = [(summary(data, w, strength, "Paired", seed), summary(data, w, 0, "Paired", seed))
                 for seed in sorted({s for s, _ in CASES})]
        gains = [r["raw_hits"] - base["raw_hits"] for r, base in pairs]
        print(w, strength, ",".join(map(str, gains)), sum(passed(*p) for p in pairs), sep="\t")
