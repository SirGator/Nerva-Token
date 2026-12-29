"""Replay the same single-syllable perturbations at the frozen developmental checkpoints."""

import argparse
from itertools import product
from pathlib import Path

import dialog_word_foils as x

z, p, w, h, t, r = x.z, x.p, x.w, x.h, x.t, x.r
STUDIES = ("zaluko-hints", "zaluko-ports")


def probes(seed):
    return [
        h.hint(a, c, animal)
        for a, animal, c in product(z.names(seed, z.NEW), z.CATEGORY, x.names(seed))
        if len(x.distance(a, c)) <= 1
    ]


def cases(root):
    for study in STUDIES:
        data = r.read(root / (study + ".json.gz"))
        for run in data["runs"]:
            seed, arm = run["seed"], run["arm"]
            if study == STUDIES[0]:
                code = t.Code(z.ALPHABET, 0, [])
                wait = 2
                y = w.decode(run["observations"][-1], h.b.questions(h.panel(seed)), z.ALPHABET)
            else:
                code = p.prepare(seed, arm)[2]
                wait = 3 - p.ARMS[arm][-1]
                y = t.decode(
                    run["observations"][-1],
                    code,
                    h.b.questions(h.panel(seed)),
                    data["engine"],
                    wait,
                )
            yield study, run, code, wait, y


def replay(root, binary):
    runs = []
    for study, run, code, wait, _ in cases(root):
        seed = run["seed"]
        file = root / study / run["arm"] / str(seed) / "4.nvt"
        if w.engines.digest(file) != run["final"]:
            raise ValueError("wrong checkpoint")
        runs.append(t.predict(binary, file, probes(seed), code, wait))
    return {"engine": w.engines.digest(binary), "runs": runs}


def verify(root, data):
    for (study, run, code, wait, known), obs in zip(cases(root), data["runs"], strict=True):
        if obs["sha256"] != run["final"]:
            raise ValueError("checkpoint differs from original")
        qs = probes(run["seed"])
        y = t.decode(obs, code, qs, data["engine"], wait)
        if any(known[k] != y[k] for k in y if k in known):
            raise ValueError("repeated output changed")
        hits = {k: [] for k in (0, 1, 2, 3)}
        good = {}
        for q in qs:
            a = q.prompt.split(" ")[1]
            c = q.prompt.split(" ")[-1][:-1]
            pos = 0 if c == a else x.distance(a, c)[0] + 1
            ok = y[q.prompt] == q.answer
            hits[pos].append(ok)
            good[a] = good.get(a, True) and ok
        yield study, run["arm"], hits, sum(good.values())


def describe(root, data):
    print("study arm same first middle last full")
    for study, arm, hits, n in verify(root, data):
        print(study, arm, *(f"{sum(v)}/{len(v)}" for v in hits.values()), n)
    print(
        "cpu,KiB",
        sum(a["cpu_s"] for a in data["runs"]),
        max(a["peak_rss_kib"] for a in data["runs"]),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--binary", type=Path)
    args = cli.parse_args()
    root = args.root or args.archive.parent
    if args.binary:
        if args.archive.exists():
            cli.error("specify fresh destination")
        r.write(args.archive, replay(root, args.binary))
    describe(root, r.read(args.archive))
