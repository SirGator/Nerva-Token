"""Audit the trace intervention against the original frozen first-token responses."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import math
from pathlib import Path
import shutil
from statistics import mean
import subprocess
import tempfile

from direct_data import read
from direct_frozen_binding import grouped
from direct_stories import measure, write

ROOT = Path(__file__).resolve().parents[1]
CHANGES = {"animals": (1, [5, 11]), "places": (5, [2, 8]), "order": (4, [2, 5, 8, 11])}


def decompose(r):
    a, b = r["first"], r["other"]
    natural, swapped = (r["aa"], r["bb"]), (r["ab"], r["ba"])
    aa, ab, ba, bb = [float(r[f"d_{cell}"]) for cell in ("aa", "ab", "ba", "bb")]
    for token, d in zip(natural + swapped, (aa, bb, ab, ba), strict=True):
        if not math.isfinite(d) or (token == a and d < 0) or (token == b and d > 0):
            raise ValueError("invalid logit margin")
    trace = ((aa-ab)+(ba-bb))/2
    rest = ((aa-ba)+(ab-bb))/2
    if not math.isclose(trace+rest, aa-bb, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError("inconsistent effects")
    # For margin m the two donor advantages are -ab and ba.
    # This equality checks both signs independently of the winners.
    if not math.isclose(trace-rest-abs(ab+ba), 2*min(-ab, ba), rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError("crossed donor margin mismatch")
    return aa-bb, trace, rest, abs(aa-ab-ba+bb)


def analyze(records, previous, change):
    mask, positions = CHANGES[change]
    if [(int(r["i"]), int(r["j"])) for r in records] != [(i, i^mask) for i in range(96) if i < (i^mask)]:
        raise ValueError("unbalanced assignment contrasts")
    counts = Counter()
    effects = []
    for r in records:
        i, j = int(r["i"]), int(r["j"])
        x, y = previous[i], previous[j]
        diff = [k for k, (a, b) in enumerate(zip(x["prompt"].split(), y["prompt"].split(), strict=True)) if a != b]
        a, b = r["first"], r["other"]
        target = (a, a if change == "order" else b)
        natural, swapped = (r["aa"], r["bb"]), (r["ab"], r["ba"])
        if (diff != positions or a == b or b != previous[i ^ 2]["target"].split()[0]
                or natural != tuple(p["continuation"].split()[0] for p in (x, y))
                or target != tuple(p["target"].split()[0] for p in (x, y))):
            raise ValueError("unmatched control or intervention")
        effects.append(decompose(r))
        counts["changed"] += sum(u != v for u, v in zip(natural, swapped))
        counts["correct"] += natural == target
        counts["keep"] += swapped == target
        counts["keep_given_correct"] += natural == swapped == target
        if change != "order":
            counts["donor"] += swapped == target[::-1]
            counts["donor_given_correct"] += natural == target and swapped == target[::-1]
    result = dict(change=change, **{k: counts[k] for k in ("changed", "correct", "keep", "keep_given_correct",
                                                         "donor", "donor_given_correct")})
    result["other_given_correct"] = counts["correct"]-counts["keep_given_correct"]-counts["donor_given_correct"]
    for field, scores in zip(("total", "trace", "rest", "absolute_interaction"), zip(*effects), strict=True):
        result[field] = f"{mean(scores):.8f}"
    return result


def audit(path, training):
    tag = ("arm", "duration")
    baseline = grouped(training / "free.tsv", tag, "validation")
    results = grouped(path, (*tag, "change"))
    if set(results) != {k + (c,) for k in baseline for c in CHANGES}:
        raise ValueError("unexpected set of interventions")
    replay = training.with_name(training.name + "-replay") / "results.tsv"
    expected = grouped(replay, tag, "validation") if replay.is_file() else None
    if expected is not None and set(expected) != set(baseline):
        raise ValueError("unexpected set of frozen graphs")
    summary = []
    elapsed, rss = 0, 0
    for key, prev in baseline.items():
        strong = True
        metadata = set()
        if [int(r["row"]) for r in prev] != list(range(96)):
            raise ValueError("missing original answers")
        for change in CHANGES:
            rows = results[key + (change,)]
            for r in rows:
                metadata.add(tuple(r[k] for k in ("sha256", "elapsed_seconds", "peak_rss_kib")))
            values = analyze(rows, prev, change)
            n = values["correct"]
            threshold = (10*values["keep_given_correct"] >= 9*n if change == "order"
                         else 3*values["donor_given_correct"] >= 2*n)
            strong &= n >= 12 and threshold
            summary.append(dict(arm=key[0], duration=key[1], **values))
            print(key[0], change, "eligible", n, "stay", values["keep_given_correct"],
                  "donor", values["donor_given_correct"], "switch", values["changed"],
                  "trace", values["trace"], "rest", values["rest"])
        if len(metadata) != 1:
            raise ValueError("changed model during intervention")
        sha, seconds, storage = metadata.pop()
        if len(bytes.fromhex(sha)) != 32 or not 0 < float(seconds) < math.inf or int(storage) <= 0:
            raise ValueError("missing resource or archive information")
        if expected is not None and (len(expected[key]) != 1 or expected[key][0]["sha256"] != sha):
            raise ValueError("different graph from the frozen replay")
        elapsed += float(seconds)
        rss = max(rss, int(storage))
        print("strong transfer", key, strong)
    print("seconds", elapsed, "peak KiB", rss)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, default=ROOT / "direct-binding-practice")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--models", type=Path)
    group.add_argument("--report", type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if args.report:
        summary = audit(args.report, args.training)
        actual = [{k: str(v) for k, v in r.items()} for r in summary]
        if read(args.report.with_name("summary.tsv")) != actual:
            raise ValueError("summary does not match interventions")
        return
    directory = Path(tempfile.mkdtemp(prefix="nerva-swap-"))
    print(directory, flush=True)
    subprocess.run(["cargo", "build", "--release", "--locked", "--example", "neural_signal",
                    "--features", "checkpoint"], check=True)
    binary = directory / "neural_signal"
    shutil.copy("target/release/examples/neural_signal", binary)

    def evaluate(key):
        arm, duration = key
        path = args.models / f"{arm}-{duration}.nvt"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        out = directory / f"{arm}.tsv"
        seconds, peak = measure(binary, ["--binding-load", "--exchange", path], out)
        return [dict(arm=arm, duration=duration, **r, sha256=digest, elapsed_seconds=f"{seconds:.6f}",
                     peak_rss_kib=peak) for r in read(out)]

    records = grouped(args.training / "results.tsv", ("arm", "duration"), "validation")
    with ThreadPoolExecutor(args.jobs) as pool:
        groups = list(pool.map(evaluate, records))
    path = directory / "results.tsv"
    write(path, [r for g in groups for r in g])
    write(directory / "summary.tsv", audit(path, args.training))


if __name__ == "__main__":
    main()
