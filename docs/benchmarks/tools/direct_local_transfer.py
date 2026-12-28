"""Audit transfer to unseen noun/modal pairs including four matched I permutations."""
import argparse
import math
from itertools import product
from pathlib import Path

from direct_local_pairing import EXAMPLE, WORDS, collect, read, winner

ROOT = Path(__file__).resolve().parents[1] / "direct-local-transfer"
SEEDS = range(15651, 15671)
MODALS = ["können", "sollen", "wollen", "dürfen"]
SWAPS = tuple(f"permuted-{i}" for i in range(4))
ARMS = ("local", "random", "block-e", "block-i", "zeroed", "no-write", *SWAPS)


def verify(row):
    i, m, seed = [int(row[k]) for k in ("row", "modal", "seed")]
    verb = 8 + (i + int(row["shift"])) % 8
    assert ((i + seed) % 4 == m - 16) == (row["unseen"] == "1")
    assert 0 <= i < 8 and 16 <= m < 20 and row["unseen"] in ("0", "1")
    assert WORDS[i] == row["noun"] and WORDS[verb] == row["word"]
    assert MODALS[m - 16] == row["aux"] and int(row["target"]) == verb
    raw = list(map(float, row["logits"].split(",")))
    assert len(raw) == 21 and all(map(math.isfinite, raw))
    chosen = winner(raw)
    stop = int(row["stop"])
    assert chosen == int(row["verb"]) and 0 <= stop <= 21 and (chosen != 21 or stop == 21)
    nll = math.log(math.fsum(map(math.exp, raw))) - raw[verb]
    return (chosen == verb and stop == 20, chosen == verb, nll,
            winner(raw[8:16]) == verb - 8, chosen == 20, 16 <= chosen < 20)


def report(base, jobs=None):
    commands = [(EXAMPLE, "--local-pairing", "transfer", s, j)
                for s, j in product(SEEDS, (0, 3))]
    if jobs:
        collect(base, commands, jobs)
    metrics, edges, permutations = {}, {}, {}
    for row in read(base, commands):
        s, j, i, m = (int(row[k]) for k in ("seed", "shift", "row", "modal"))
        arm = row["arm"]
        assert (arm, s, j, i, m) not in metrics
        metrics[arm, s, j, i, m] = verify(row)
        counts = tuple(int(row[x]) for x in ("e", "i", "live_e", "live_i"))
        e, inh, le, li = counts
        assert 0 <= le <= e and 0 <= li <= inh and e + inh <= 21 * 16
        assert edges.setdefault((arm, s, j), counts) == counts
        if arm in SWAPS:
            cycle = tuple(map(int, row["cycle"].split(",")))
            assert sorted(cycle) == list(range(46, 256, 5))
            assert permutations.setdefault((s, arm), cycle) == cycle
        else:
            assert not row["cycle"]
    assert set(metrics) == set(product(ARMS, SEEDS, (0, 3), range(8), range(16, 20)))
    for s, j in product(SEEDS, (0, 3)):
        assert len({permutations[s, arm] for arm in SWAPS}) == 4
        e, inh, le, li = edges["local", s, j]
        assert edges["random", s, j][:2] == (e, inh)
        assert edges["block-e", s, j] == (e, inh, 0, li)
        assert edges["block-i", s, j] == (e, inh, le, 0)
        for arm in ("zeroed", "no-write", *SWAPS):
            assert edges[arm, s, j] == (e, inh, le, li)
    for unseen in (False, True):
        print("unseen", unseen, "arm pairs free verb mean-NLL restricted stop-early modal-again")
        by_graph = {}
        for arm in ARMS:
            per_graph = []
            rows = []
            for s in SEEDS:
                pairs = 0
                for i, m in product(range(8), range(16, 20)):
                    if ((s + i) % 4 == m - 16) != unseen:
                        continue
                    observations = [metrics[arm, s, j, i, m] for j in (0, 3)]
                    rows.extend(observations)
                    pairs += all(v[0] for v in observations)
                per_graph.append(pairs)
            by_graph[arm] = per_graph
            free, verb, nll, restricted, stop, modal = map(math.fsum, zip(*rows))
            print(arm, sum(per_graph), int(free), int(verb), round(nll / len(rows), 6),
                  int(restricted), int(stop), int(modal))
        means = [sum(v) / len(v) for v in zip(*(by_graph[k] for k in SWAPS))]
        diff = [x - y for x, y in zip(by_graph["local"], means)]
        wins = sum(d > 0 for d in diff)
        print("permuted mean, delta, wins", sum(means), sum(diff), wins)
        if unseen:
            quality = sum(by_graph["local"])
            print("criteria", quality >= 128 and quality - sum(by_graph["random"]) >= 40,
                  sum(diff) >= 16 and wins >= 14)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--report", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    report(args.collect or args.report, args.jobs if args.collect else None)


if __name__ == "__main__":
    main()
