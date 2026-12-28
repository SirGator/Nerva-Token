"""Audit the candidate budget and receptor strength study."""
import argparse
import csv
import math
from itertools import product
from pathlib import Path
from statistics import median

from direct_local_pairing import EXAMPLE, collect, read
from direct_local_transfer import ARMS, SWAPS, verify

ROOT = Path(__file__).resolve().parents[1] / "direct-local-pool"
DEV = range(15671, 15676)
TEST = range(15676, 15696)
WIDTHS = (64, 128, 214)
SCALES = ("0.1", "0.25", "0.5", "1")
STEPS = (16, 64, 256)


def tag(width, strength, n):
    return f"{width}/{strength}/{n}"


def cmd(s, j, w, c, mode, n):
    return EXAMPLE, "--local-pairing", "transfer", s, j, w, c, mode, n


def crossed(selected):
    width, strength, n = selected
    cells = list(dict.fromkeys([*product((64, width), ("1", strength), (n,)), (64, "1", 256)]))
    return [cell for cell in cells if cell != selected]


def commands(seeds, selected):
    for s, j in product(seeds, (0, 3)):
        if selected is None:
            for w, c in product(WIDTHS, SCALES):
                yield cmd(s, j, w, c, "grid", 256)
        else:
            w, c, n = selected
            yield cmd(s, j, w, c, "controls", n)
            for w, c, n in crossed(selected):
                yield cmd(s, j, w, c, "single", n)


def metrics(path, selected=None, jobs=None):
    dev = selected is None
    seeds = DEV if dev else TEST
    trials = list(commands(seeds, selected))
    if jobs:
        collect(path, trials, jobs)
    configs = list(product(WIDTHS, SCALES, STEPS)) if dev else crossed(selected)
    names = [tag(*cell) for cell in configs] + ([] if dev else list(ARMS))
    obs, counts, cycles = {}, {}, {}
    for r in read(path, trials):
        s, j, i, m = map(int, (r["seed"], r["shift"], r["row"], r["modal"]))
        arm = r["arm"]
        assert (arm, s, j, i, m) not in obs
        obs[arm, s, j, i, m] = verify(r)
        edges = tuple(int(r[k]) for k in ("e", "i", "live_e", "live_i"))
        e, inh, le, li = edges
        assert 0 <= le <= e and 0 <= li <= inh and e + inh <= 21 * 16
        assert counts.setdefault((arm, s, j), edges) == edges
        if arm in SWAPS:
            cycle = tuple(map(int, r["cycle"].split(",")))
            assert sorted(cycle) == list(range(46, 256, 5))
            assert cycles.setdefault((arm, s), cycle) == cycle
        else:
            assert not r["cycle"]
    assert set(obs) == set(product(names, seeds, (0, 3), range(8), range(16, 20)))
    if not dev:
        for s, j in product(seeds, (0, 3)):
            assert len({cycles[arm, s] for arm in SWAPS}) == 4
            e, inh, le, li = counts["local", s, j]
            assert counts["random", s, j][:2] == (e, inh)
            assert counts["block-e", s, j] == (e, inh, 0, li)
            assert counts["block-i", s, j] == (e, inh, le, 0)
            for arm in (*SWAPS, "zeroed", "no-write"):
                assert counts[arm, s, j] == (e, inh, le, li)
    stats, graphs, known = {}, {}, {}
    for arm in names:
        values, graph = [], []
        for s in seeds:
            both = 0
            for i in range(8):
                m = 16 + (s + i) % 4
                results = [obs[arm, s, j, i, m] for j in (0, 3)]
                both += all(r[0] for r in results)
                values.extend(results)
            graph.append(both)
        known[arm] = sum(
            all(obs[arm, s, j, i, m][0] for j in (0, 3))
            for s, i, m in product(seeds, range(8), range(16, 20))
            if m != 16 + (s + i) % 4
        )
        graphs[arm] = graph
        free, verb, nll, restricted, stop, again = map(math.fsum, zip(*values))
        stats[arm] = (sum(graph), int(free), round(nll / len(values), 9), int(verb),
                      int(restricted), int(stop), int(again))
    print("setting pairs free nll verb restricted premature-stop repeated-modal known-pairs")
    for name in sorted(names, key=lambda a: (-stats[a][0], -stats[a][1], stats[a][2])):
        print(name, *stats[name], known[name])
    if dev:
        def rank(k):
            w, c, n = k
            pairs, free, _, *_ = stats[tag(*k)]
            nll = math.fsum(obs[tag(*k), s, j, i, 16 + (s + i) % 4][2]
                            for s, j, i in product(seeds, (0, 3), range(8)))
            return -pairs, -free, nll, w * n, w, float(c)

        with (path / "resources.tsv").open() as f:
            records = list(csv.DictReader(f, delimiter="\t"))
        for w in WIDTHS:
            times = [float(r["cpu_seconds"]) for r in records if r["command"].split()[4] == str(w)]
            print(w, "median CPU s", round(median(times), 4))
        best = min(configs, key=rank)
        print("selected", *best, flush=True)
        return best
    quality = stats["local"][0]
    print("quality", quality >= 128 and quality - stats["random"][0] >= 40)
    means = [sum(v)/len(v) for v in zip(*(graphs[a] for a in SWAPS))]
    ref = graphs.get("64/1/256", graphs["local"])
    for label, competitor in (("reference", ref), ("I permutations", means)):
        diff = [a - b for a, b in zip(graphs["local"], competitor)]
        wins = sum(d > 0 for d in diff)
        print(label, "gain", sum(diff), "wins", wins, "passes", sum(diff) >= 16 and wins >= 14)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--report", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    base = args.collect or args.report
    jobs = args.jobs if args.collect else None
    best = metrics(base / "development", jobs=jobs)
    metrics(base / "confirmation", best, jobs)


if __name__ == "__main__":
    main()
