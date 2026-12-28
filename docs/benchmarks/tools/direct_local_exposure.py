"""Recompute all growth decisions and split their local covariance by history."""
import argparse
import csv
import gzip
import io
import math
import shutil
from collections import Counter
from itertools import product
from pathlib import Path

from direct_local_pairing import collect, read
from direct_local_stories import PREFIX

ROOT = Path(__file__).resolve().parents[1] / "direct-local-exposure"
TEST = range(16164, 16174)
COMMANDS = [(*PREFIX, "exposure", s, d) for s, d in product(TEST, (0, 3))]
EPS = 0.00009999999747378752   # f32(1e-4)
TAU = 0.0000009999999974752427  # f32(1e-6)


def extract(rows):
    import numpy as np

    def unpack(hexes, n):
        out = np.frombuffer(bytes.fromhex(hexes), dtype=">f4").astype(np.float64).reshape(n, 72)
        assert np.isfinite(out).all()
        return out

    def moments(x, y):
        xx, yy = x.mean(axis=1), y.mean(axis=1)
        u = x - xx[:, None]
        return xx, yy, (u * u).mean(axis=1), (y-yy[:, None]) @ u.T / x.shape[1]

    def scores(mask, cov, var):
        z = polarity * cov / np.sqrt(var + EPS)
        z[mask | (z <= TAU)] = -np.inf
        index = z.argmax(axis=1)
        best = z[np.arange(len(z)), index]
        return np.where(np.isfinite(best), index, -1), best

    for seed in TEST:
        initial = None
        for shift in (0, 3):
            used = np.zeros((21, 214), dtype=bool)
            for n in range(0, 256, 4):
                if (used.sum(axis=1) == 16).all():
                    break
                r = next(rows)
                assert [int(r[k]) for k in ("seed", "shift", "epoch")] == [seed, shift, n]
                signs = r["signs"]
                assert len(signs) == 214 and set(signs) == {"E", "I"}
                if initial is None:
                    initial = signs
                assert initial == signs
                polarity = np.array([1 if p == "E" else -1 for p in signs])
                x = unpack(r["x"], 214)
                y = unpack(r["paired"], 21) - unpack(r["free"], 21)
                mask = used | (used.sum(axis=1) == 16)[:, None]
                _, _, var, cov = moments(x, y)
                winner, top = scores(mask, cov, var)
                native = [int(i)-42 if i != "-" else -1 for i in r["selected"].split(",")]
                assert native == winner.tolist(), (seed, shift, n, native, winner)
                for split in (0, 12):
                    first = np.arange(72)//3 == split
                    xa, ya, va, ca = moments(x[:, first], y[:, first])
                    xb, yb, vb, cb = moments(x[:, ~first], y[:, ~first])
                    u = (va + 23*vb)/24
                    c = (ca + 23*cb)/24
                    dx, dy = xa-xb, ya-yb
                    assert np.allclose(var, u + 23/576*dx*dx, atol=1e-14, rtol=1e-12)
                    assert np.allclose(cov, c + 23/576*np.outer(dy, dx), atol=1e-14, rtol=1e-12)
                    alt, best = scores(mask, c, var)
                    both, other = scores(mask, c, u)
                    for j, i in enumerate(winner):
                        if i < 0:
                            continue
                        yield dict(seed=seed, shift=shift, epoch=n, receiver=j+21, source=i+42,
                                   sign=signs[i], split=split+1, eligible=(~mask[j]).sum(),
                                   cov=cov[j, i], var=var[i], score=top[j], dx=dx[i], dy=dy[j],
                                   ca=ca[j, i], cb=cb[j, i], va=va[i], vb=vb[i],
                                   alternative=alt[j]+42 if alt[j] >= 0 else "-",
                                   best=best[j] if alt[j] >= 0 else "-",
                                   centered=both[j]+42 if both[j] >= 0 else "-",
                                   other=other[j] if both[j] >= 0 else "-")
                for j, i in enumerate(winner):
                    if i >= 0:
                        used[j, i] = True
            assert (used.sum(axis=1) == 16).all()
    assert next(rows, None) is None


def reduce_windows(root):
    raw = root / "raw"
    shutil.copyfile(raw / "resources.tsv", root / "resources.tsv")
    records = extract(read(raw, COMMANDS))
    with (root / "results.tsv.gz").open("xb") as f, gzip.GzipFile(
            filename="", fileobj=f, mode="wb", mtime=0) as g, io.TextIOWrapper(g) as out:
        first = next(records)
        write = csv.DictWriter(out, fieldnames=first.keys(), delimiter="\t", lineterminator="\n")
        write.writeheader()
        write.writerow(first)
        write.writerows(records)


def same(x, y):
    return math.isclose(x, y, abs_tol=1e-14, rel_tol=1e-12)


def analyze(row):
    cov, var, score, dx, dy, ca, cb, va, vb = (float(row[k]) for k in
        ("cov", "var", "score", "dx", "dy", "ca", "cb", "va", "vb"))
    assert min(va, vb, var) >= 0
    assert row["sign"] in ("E", "I")
    p = 1 if row["sign"] == "E" else -1
    assert score > TAU and same(score, p*cov/math.sqrt(var + EPS))
    within = (ca + 23*cb)/24
    center = (va + 23*vb)/24
    assert same(cov, within + (23/576)*dx*dy)
    assert same(var, center + (23/576)*dx**2)

    original = int(row["source"])
    stats = Counter(count=1, reversed=int(p*within < 0), opposite=int(p*ca < 0 and p*cb < 0))
    for decision, strength, denom in (("alternative", "best", var), ("centered", "other", center)):
        corrected = p*within/math.sqrt(denom + EPS)
        label = row[decision]
        stats[decision+"_lost"] = int(corrected <= TAU)
        if label == "-":
            assert row[strength] == "-" and corrected <= TAU
            stats[decision+"_none"] += 1
        else:
            top = float(row[strength])
            assert 42 <= int(label) < 256 and math.isfinite(top) and top > TAU
            assert top > corrected or same(top, corrected)
            if int(label) == original:
                assert same(top, corrected) and corrected > TAU
            else:
                stats[decision+"_changed"] += 1
    return stats


def report(root):
    data = {}
    seen = set()
    for r in read(root, COMMANDS):
        s, d, n, j, x, split = (int(r[k]) for k in
                                 ("seed", "shift", "epoch", "receiver", "source", "split"))
        assert s in TEST and d in (0, 3) and 21 <= j < 42 and 42 <= x < 256
        assert n in range(0, 64, 4) and split in (1, 13)
        assert int(r["eligible"]) == 214 - n//4
        key = s, d, n, j
        assert (s, d, j, x, split) not in seen
        seen.add((s, d, j, x, split))
        data.setdefault(key, {})
        assert split not in data[key]
        data[key][split] = r
    assert len(data) == 20 * 16 * 21
    totals = {(s, split, p): Counter() for s, split, p in product(TEST, (1, 13), "EI")}
    for (s, d, n, j), by_split in data.items():
        assert all(by_split[1][k] == by_split[13][k] for k in
                   ("sign", "source", "cov", "var", "score"))
        for split, r in by_split.items():
            totals[s, split, r["sign"]].update(analyze(r))

    def summed(split, seeds=TEST, polarities="EI"):
        result = Counter()
        for s, p in product(seeds, polarities):
            result.update(totals[s, split, p])
        return result

    for split, p in product((1, 13), ("E", "I", "EI")):
        print(split, p, dict(summed(split, polarities=p)))
    wins = sum(summed(1, [s])["alternative_lost"] > summed(13, [s])["alternative_lost"]
               for s in TEST)
    total = summed(1)
    print("loss fraction", total["alternative_lost"]/total["count"], wins,
          total["alternative_lost"] >= 0.05 * total["count"] and wins >= 7)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--report", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.collect:
        collect(args.collect / "raw", COMMANDS, args.jobs)
        reduce_windows(args.collect)
    report(args.collect or args.report)
