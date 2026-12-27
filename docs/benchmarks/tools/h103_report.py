"""Cross-check H103 against the original direct graph and all free sequences."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
LAYOUTS = ["seed", "balanced", "input", "output", "broad"]


def read(name):
    with (ROOT / f"{name}.tsv").open() as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def pairs(group, metric):
    return sum(int(a[metric]) * int(b[metric]) for a, b in zip(group[::2], group[1::2], strict=True))


def main():
    rows = read("h103")
    old = read("direct-signal-test")
    free = read("h103-free")
    assert len(rows) == 180 and len(free) == 4800
    exclude = {"layout", "train_seconds", "elapsed_seconds", "peak_rss_kib"}

    def normalized(table):
        return sorted(tuple(sorted((k, v) for k, v in row.items() if k not in exclude)) for row in table)

    assert normalized(r for r in rows if r["layout"] == "seed") == normalized(
        r for r in old if r["bias"] == "cell" and r["gain"] == "1" and r["lr"] == "0.004")
    groups = defaultdict(list)
    for r in free:
        groups[r["layout"], r["seed"]].append(r)
    for (layout, seed), g in groups.items():
        assert [int(r["row"]) for r in g] == list(range(320))
        assert [r["split"] for r in g] == ["original"] * 64 + ["extra"] * 256
        for a, b in zip(g[::2], g[1::2], strict=True):
            assert a["prompt"].rsplit(" ", 1)[0] == b["prompt"].rsplit(" ", 1)[0]
            assert a["target_verb"] != b["target_verb"]
        for r in g:
            words = r["continuation"].split()
            assert int(r["correct_verb"]) == (words[8:9] == [r["target_verb"]])
            assert 0 <= int(r["exact"]) <= int(r["valid"]) <= int(r["correct_verb"]) <= 1
        scored, = (r for r in rows if (r["layout"], r["seed"], r["data"], r["stage"])
                   == (layout, seed, "stories", "test"))
        assert pairs(g[:64], "correct_verb") == int(scored["free_pairs"])
        assert sum(int(r["exact"]) for r in g[:64]) == int(scored["free_exact"])
    losses = {}
    for layout in LAYOUTS:
        for corpus in ["stories", "books"]:
            tested = [r for r in rows if r["data"] == corpus and r["layout"] == layout and r["stage"] == "test"]
            assert sorted(int(r["seed"]) for r in tested) == [13501, 13502, 13503]
            assert all((r["updates"], r["scored"], r["train_targets"]) == ("1024", "1408", "90112") for r in tested)
            losses[layout, corpus] = [float(r["nll"]) for r in tested]
            print(layout, corpus, f"NLL={mean(losses[layout, corpus]):.6f}",
                  "hits", sum(int(r["hits"]) for r in tested))
        for split in ["original", "extra"]:
            g = [r for r in free if r["layout"] == layout and r["split"] == split]
            print(split, "valid", sum(int(r["valid"]) for r in g), "pairs", pairs(g, "valid"),
                  "distinct prompts", len(set(r["prompt"] for r in g)))
    for corpus in ["stories", "books"]:
        score = {k: mean(losses[k, corpus]) for k in LAYOUTS}
        delta = [a-b for a, b in zip(losses["broad", corpus], losses["balanced", corpus], strict=True)]
        print(corpus, "broad-balanced", delta, "interaction",
              score["broad"]-score["input"]-score["output"]+score["balanced"])


if __name__ == "__main__":
    main()
