"""Mix single questions and short dialogues in the same three-phase program training."""

import argparse
from pathlib import Path

import dialog_identifier_conversations as x

r, p = x.r, x.p
PLANS = {"pairs": "2", "quarter": "1,2,2,2", "half": "1,2", "four": "1,4,4"}


def recipe(tag):
    return p.recipe(x.SEED) + ["--turns", PLANS[tag]]


def compare(runs, prior):
    if (
        len(runs) != len(PLANS)
        or {v["trained_turns"] for v in runs} != set(PLANS)
        or len({v["engine_sha256"] for v in runs}) != 1
    ):
        raise ValueError("missing plan or changed engine")
    if prior["trained_turns"] != 2:
        raise ValueError("require the fixed two-turn comparison")
    x.verify(prior)
    results = {}
    for v in runs:
        k = v["trained_turns"]
        results[k] = x.describe(v, design=recipe)
        if k == "pairs" and (
            v["sha256"] != prior["sha256"]
            or any(
                a["records"] != b["records"]
                for a, b in (
                    (v, prior),
                    (v["stream"], prior["stream"]),
                    *zip(v["endings"]["trajectory"], prior["endings"]["trajectory"], strict=True),
                )
            )
        ):
            raise ValueError("repeated two-turn run changed weights or predictions")

    def score(k):
        a = results[k]
        return a[1, "correct"], a[8, "correct"], a["retained"]

    for k in PLANS:
        if k == "pairs":
            continue
        change = [cur - ref for cur, ref in zip(score(k), score("pairs"), strict=True)]
        print("delta", k, *change)
        if k == "quarter":
            first, last, stable = change
            print("primary", first >= 62 and last >= -31 and stable >= 0)
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path, nargs="+")
    cli.add_argument("--prior", type=Path)
    cli.add_argument("--train", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--plan", choices=PLANS)
    v = cli.parse_args()
    if v.train:
        if len(v.archive) != 1 or not v.binary or not v.plan or v.archive[0].exists():
            cli.error("specify one new archive, --plan, --binary and a new --train directory")
        r.write(v.archive[0], x.fit(v.train, v.binary, v.plan, design=recipe))
    if len(v.archive) == 1:
        x.describe(r.read(v.archive[0]), design=recipe)
    else:
        if not v.prior:
            cli.error("provide the original two-turn run as --prior")
        compare([r.read(t) for t in v.archive], r.read(v.prior))
