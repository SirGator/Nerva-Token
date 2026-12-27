"""Audit the H104 archives and score the same criterion for both initial weights."""
import csv
from itertools import product
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("Fixed", "Paired", "Shift", "Balanced")
STAGES = ("Before", "After", "Trained")
CASES = list(product(range(13501, 13504), range(8)))
COLUMNS = ("seed rotation arm min_expected_cov max_other_cov stage formed correct_edges "
           "shift_edges paths hits shift_hits contexts min_delta mean_delta nll centered_hits "
           "strong quiet_span").split()
COUNTS = COLUMNS[6:13] + ["centered_hits", "strong"]


def read(name):
    with (ROOT / name).open(encoding="ascii", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t")
        assert next(reader) == COLUMNS
        data = {}
        for row in reader:
            d = dict(zip(COLUMNS, row, strict=True))
            key = (int(d["seed"]), int(d["rotation"])), d["arm"], d["stage"]
            assert key not in data
            values = {k: int(d[k]) if k in COUNTS else float(d[k])
                      for k in COLUMNS[3:] if k != "stage"}
            assert all(0 <= values[k] <= 8 for k in COUNTS)
            assert values["correct_edges"] + values["shift_edges"] <= values["formed"]
            assert values["hits"] + values["shift_hits"] <= 8
            assert -2 <= values["min_delta"] <= values["mean_delta"] <= 2
            assert 0 <= values["quiet_span"] <= 2 and 0 <= values["nll"] <= 20
            assert all(-1 <= values[k] <= 1 for k in COLUMNS[3:5])
            data[key] = values
    assert set(data) == set(product(CASES, ARMS, STAGES))
    for c, a in product(CASES, ARMS):
        before, after, trained = (data[c, a, stage] for stage in STAGES)
        assert before["formed"] == before["paths"] == before["hits"] == 0
        assert before["contexts"] == 8
        assert all(before[k] == after[k] == trained[k] for k in COLUMNS[3:5])
        assert all(after[k] == trained[k] for k in COLUMNS[6:9])
        if a == "Fixed":
            assert before == after and before == data[c, "Paired", "Before"]
    return data


def passed(data, case):
    f, p, s, b = (data[case, a, "After"] for a in ARMS)
    return (p["correct_edges"] == p["paths"] == p["hits"] == p["contexts"] == p["strong"] == 8
            and p["min_delta"] >= 0.005 and f["hits"] < 8 and b["hits"] < 8
            and s["shift_hits"] == 8)


if __name__ == "__main__":
    main = read("h104-token.tsv")
    strong = read("h104-token-strong.tsv")
    for key, row in main.items():
        assert all(row[k] == strong[key][k] for k in COLUMNS[3:5] + COLUMNS[6:9])
        if key[2] == "Before" or not row["formed"]:
            assert row == strong[key]
    print("weight", "arm", "stage", *COUNTS, "min_delta", "mean_delta", "nll", "quiet_span", sep="\t")
    for weight, data in [(0.1, main), (0.4, strong)]:
        for a, stage in product(ARMS, STAGES):
            rows = [data[c, a, stage] for c in CASES]
            print(weight, a, stage, *(sum(r[k] for r in rows) for k in COUNTS),
                  min(r["min_delta"] for r in rows),
                  *(f"{mean(r[k] for r in rows):.7f}" for k in ("mean_delta", "nll", "quiet_span")), sep="\t")
        print(f"weight {weight}: {sum(passed(data,c) for c in CASES)}/24")
