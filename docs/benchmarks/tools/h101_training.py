"""Audit H101 phase boundaries, paired endpoints and per-character cross entropy."""
import argparse
import csv
import math
from decimal import Decimal
from itertools import product
from statistics import mean

HEADER = ("data seed arm stage phase updates train_targets cells edges learned born formed removed "
          "pruned scored nll hits chars verbs pairs free_hits free_exact free_pairs free_types free_mode free_count types mode count train_seconds").split()
DATA, ARMS, SEEDS = ("stories", "books"), ("matrix", "direct", "fixed"), range(13501, 13504)
POINTS = [("validation", n) for n in (0, 256, 512, 1024)] + [("test", 1024), ("no-write", 1024)]
CHANGES = ("born", "formed", "removed", "pruned")


def read(path, arms=ARMS):
    rows = {}
    with open(path, newline="", encoding="utf-8") as file:
        reader = csv.reader(file, delimiter="\t")
        if next(reader, None) != HEADER:
            raise ValueError("unexpected header")
        for values in reader:
            r = dict(zip(HEADER, values, strict=True))
            for k in HEADER[1:]:
                if k in ("arm", "phase", "stage"):
                    continue
                x = r[k]
                if x == "NA" and (k in ("chars", "verbs", "pairs") or k.startswith("free_")):
                    r[k] = None
                elif k in ("train_seconds", "nll"):
                    r[k] = Decimal(x)
                    if not r[k].is_finite() or r[k] < 0:
                        raise ValueError(f"invalid {k}")
                elif x.isdecimal():
                    r[k] = int(x)
                else:
                    raise ValueError(f"invalid {k}")
            key = r["data"], r["arm"], r["seed"], (r["stage"], r["updates"])
            if key in rows:
                raise ValueError(f"duplicate {key}")
            rows[key] = r
    if set(rows) != set(product(DATA, arms, SEEDS, POINTS)):
        raise ValueError("missing or unexpected cell")
    for d, a, s in product(DATA, arms, SEEDS):
        chain = [rows[d, a, s, p] for p in POINTS]
        for i, r in enumerate(chain):
            stage, n = POINTS[i]
            phase = ("Development", "Development", "Consolidation", "FineTuning")[min(i, 3)]
            extra = r["cells"] + 1 if a == "bias" else 2 + 36585 * (a == "matrix")
            if (r["phase"] != phase or r["train_targets"] != 88*n or r["scored"] != 1408
                    or r["cells"] != 1000+r["born"]-r["removed"] or r["cells"] > 1064
                    or r["edges"] != 16000+r["formed"]-r["pruned"] or r["formed"] != 2*r["born"]
                    or r["learned"] != r["edges"] + extra or r["hits"] > 1408):
                raise ValueError(f"bad accounting for {d} {a} {s} {n}")
            if (not 1 <= r["types"] <= 135 or r["mode"] >= 135
                    or r["count"] * r["types"] < 1408 or r["count"] + r["types"] > 1409):
                raise ValueError("invalid histogram")
            if (not n or a == "fixed") and any(r[k] for k in CHANGES):
                raise ValueError("unexpected topology changes")
            if i:
                prev = chain[i-1]
                delta = [r[k]-prev[k] for k in CHANGES]
                if (min(delta) < 0 or delta[0] > (256 if i == 1 else 0)
                        or delta[3] > (0, 256, 512, 0, 0, 0)[i] or (i >= 3 and any(delta))
                        or r["train_seconds"] < prev["train_seconds"]):
                    raise ValueError("invalid phase transition")
            if d == "stories":
                v, p = r["verbs"], r["pairs"]
                if None in (v, p) or r["chars"] is not None or not (v <= 64 and 2*p <= v <= 32+p and v <= r["hits"]):
                    raise ValueError("invalid verb pair totals")
            elif r["chars"] != (2430 if stage == "validation" else 2516) or any(
                    r[k] is not None for k in ("verbs", "pairs")):
                raise ValueError("invalid book denominators")
            if stage == "test":
                if any(r[k] is None for k in ("free_types", "free_count", "free_mode", "free_hits", "free_exact")):
                    raise ValueError("missing generation totals")
                if (not 1 <= r["free_types"] <= 135 or r["free_mode"] >= 135
                        or not 1 <= r["free_count"] <= 769-r["free_types"]
                        or (d == "books" and r["free_count"] * r["free_types"] < 768)):
                    raise ValueError("invalid free mode")
                if not 12*r["free_exact"] <= r["free_hits"] <= 704+r["free_exact"]:
                    raise ValueError("invalid free continuation counts")
                if d == "stories" and not (r["free_pairs"] is not None and r["free_pairs"] <= 32
                                           and 2*r["free_pairs"] <= r["free_hits"]):
                    raise ValueError("invalid free verb count")
                if d == "books" and r["free_pairs"] is not None:
                    raise ValueError("book pair count")
            elif any(v is not None for k, v in r.items() if k.startswith("free_")):
                raise ValueError("unexpected generation metrics")
        if a == "fixed":
            direct = rows[d, "direct", s, POINTS[0]]
            if any(chain[0][k] != direct[k] for k in HEADER if k != "arm"):
                raise ValueError("direct and fixed differ before training")
    return rows


def report(rows, arms):
    print("data arm validation_nll[0,256,512,1024] test_nll[min/mean/max] top1_pct "
          "bpc verbs pairs no_write_delta free_hits free_exact free_pairs learned[min/max] types[seeds] mode[seeds] count[seeds]".replace(" ", "\t"))
    for d, a in product(DATA, arms):
        def series(p, k="nll"):
            return [rows[d, a, s, p][k] for s in SEEDS]
        test, off = POINTS[-2:]
        loss = series(test)
        avg = mean(loss)
        def total(k):
            values = series(test, k)
            return "NA" if None in values else sum(values)
        print(d, a, "/".join(f"{mean(series(p)):.5f}" for p in POINTS[:4]),
              f"{min(loss):.5f}/{avg:.5f}/{max(loss):.5f}", f"{100*total('hits')/4224:.3f}",
              f"{float(avg)*4224/total('chars')/math.log(2):.5f}" if d == "books" else "NA",
              total("verbs"), total("pairs"), f"{mean(series(off))-avg:+.6f}",
              total("free_hits"), total("free_exact"), total("free_pairs"),
              f"{min(series(test, 'learned'))}/{max(series(test, 'learned'))}",
              *("/".join(map(str, series(test, k))) for k in ("types", "mode", "count")), sep="\t")
    threshold = Decimal("0.03")
    print("data\tseed\tdirect_minus_matrix\tdirect_minus_fixed\tpair_gain\twithin_loss\tcontext_pass\tstructure")
    for d, s in product(DATA, SEEDS):
        m, n, f = (rows[d, a, s, POINTS[-2]] for a in ARMS)
        dm, df = n["nll"] - m["nll"], n["nll"] - f["nll"]
        gain = n["pairs"]-m["pairs"] if d == "stories" else "NA"
        print(d, s, dm, df, gain, dm <= threshold,
              (dm <= threshold and gain >= 4) if d == "stories" else "NA",
              "direct" if df <= -threshold else "fixed" if df >= threshold else "-", sep="\t")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data")
    parser.add_argument("--bias")
    args = parser.parse_args()
    rows = read(args.data)
    if args.bias:
        rows.update(read(args.bias, ("bias",)))
        for d, s in product(DATA, SEEDS):
            b, n = (rows[d, a, s, POINTS[0]] for a in ("bias", "direct"))
            if any(b[k] != n[k] for k in HEADER if k not in ("arm", "learned")):
                raise ValueError("different initial predictions")
    report(rows, ARMS + (("bias",) if args.bias else ()))
    if args.bias:
        print("data\tseed\tdirect_minus_bias\tbias_pass")
        for d, s in product(DATA, SEEDS):
            gain = rows[d, "direct", s, POINTS[-2]]["nll"] - rows[d, "bias", s, POINTS[-2]]["nll"]
            print(d, s, gain, gain >= Decimal("0.03"), sep="\t")
