"""Can ordinary contacts from the interior to receptors support variable onset?"""

import argparse
from itertools import product
from pathlib import Path

import dialog_word_preparation as p

t, o, r = p.t, p.o, p.r
PLANS = ("within-learn", "within-negative", "spread-r10")
PREP = ("now", "quiet", "cue", "rest", "sustain")
COUNTS = (0, 1, 4, 8, 16)
ARMS = {f"{k}-{m}-f{n}": (k, m, n) for k, m, n in product(PLANS, PREP, COUNTS)}


def design(s, k):
    cfg, m, n = ARMS[k]
    groups, seq, opts = p.program(s, cfg, m)
    if n:
        opts += ["--input-feedback", str(n)]
    return groups, seq, opts


def train(root, binary, jobs):
    return p.train(root, binary, jobs, arms=ARMS, design=design)


def controls(data, prior, onset):
    references = {(v["seed"], v["arm"]): v for src in (prior, onset) for v in src["runs"]}
    batches = {}
    for v in data["runs"]:
        s, k = v["seed"], v["arm"]
        cfg, m, n = ARMS[k]
        key = (s, cfg, m)
        batch = v["train"], v["plan"]
        if batches.setdefault(key, batch) != batch:
            raise ValueError("unmatched exposure")
        if any((row["neurons"], row["edges"]) != ("54", "945") for row in v["curve"]):
            raise ValueError("different resources")
        if n:
            continue
        tag = cfg + "-near" if m == "now" else cfg + "-" + m
        # Only within-negative of these three configurations was trained
        # without pre-stimulation in the previous onset study.
        if m == "now" and cfg not in o.CONFIG:
            continue
        orig = references[s, tag]
        if (orig["final"], orig["train"], orig["plan"]) != (v["final"], *batch):
            raise ValueError("different unmodified graph")
        if m != "now" and any(
            v["probes"][name]["records"] != q["records"] for name, q in orig["probes"].items()
        ):
            raise ValueError("feedback-free control did not reproduce held answers")


def describe(data, prior, onset):
    controls(data, prior, onset)
    return p.describe(data, ARMS, design=design)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--jobs", type=int, default=3)
    v = cli.parse_args()
    if v.train:
        if not v.binary or v.archive.exists():
            cli.error("specify --binary and a fresh destination")
        r.write(v.archive, train(v.train, v.binary, v.jobs))
    describe(
        r.read(v.archive),
        r.read(v.archive.with_name("preparation.json.gz")),
        r.read(v.archive.with_name("delay-onset.json.gz")),
    )
