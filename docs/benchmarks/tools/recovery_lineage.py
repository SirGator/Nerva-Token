"""Follow the same held-out cases across learning steps, including transient failures."""
from argparse import ArgumentParser
import json
from pathlib import Path

from recovery import assignment_study, records, variable_records
from recovery.compile import totals
from recovery.confirmation import PLAN, SEEDS, TARGETS
from recovery.history import grid
from recovery.lineage import events, four_points, persistence
from recovery.schedule import BATCH
from recovery_assignment_compile import joined as replication
from recovery_compile import FIRST, joined as primary
from recovery_results import paired


def read_block(folder, start, variables):
    if variables:
        block = assignment_study.Block(start)
        basic, extra = assignment_study.read_pair(folder, block)
        rows = {s:dict(r, AB16=extra[s]["AB"]) for s, r in basic.items()}
        return rows, variable_records.series
    plan, rows = records.read([folder/f"study-{start}.json.gz"])
    if plan != PLAN or tuple(rows) != tuple(range(start, start+3)):
        raise ValueError("unassigned case histories")
    return rows, records.series


def timed(branch, scores, summary, name):
    """Validation has a complete grid. Do not interpolate within observation intervals."""
    sample = branch["12"]
    ticks = grid(sample["arm"]["lesson"], int(sample["curve"][-1]["update"]),
                 sample["plan_spec"]["epochs"])
    if (list(scores) != list(range(len(ticks)))
            or [totals(t) for t in scores.values()] != summary["validation"][name]):
        raise ValueError("invalid persistence series")
    clock = [t * BATCH for t in ticks]
    for task in TARGETS:
        for unit in ("items", "groups"):
            panels = [getattr(t[task], unit) for t in scores.values()]
            stats = persistence(clock, panels)
            if name == "AB" and "interference" in summary:
                reference = [t[task][unit]["retained"] for t in summary["interference"]]
                if reference != stats["retained"]:
                    raise ValueError("different same-ID retention")
            yield dict(metric="curve", domain="A", branch=name, task=task, unit=unit,
                       examples=clock, **stats)


def repeated(branches, series, summary):
    """Only the main study repeats both complete lessons. The second grammar has no such path."""
    for domain, key in (("A", "tests"), ("B", "b_tests")):
        ab, aba, abab = [series(branches[k], domain+"/test") for k in ("AB","AB-A","delayed")]
        n = PLAN.epochs
        if ab[n] != aba[0] or aba[n] != abab[0]:
            raise ValueError("different measurements at the same endpoint")
        panels = [ab[0], ab[n], aba[n], abab[n]]
        for k, s in zip(("A", "AB", "AB-A", "delayed"), panels, strict=True):
            if k in summary[key] and totals(s) != summary[key][k]:
                raise ValueError("unmatched endpoint")
        for task in TARGETS:
            for unit in ("items", "groups"):
                counts = four_points(*(getattr(t[task], unit) for t in panels))
                rates = events(counts)
                if domain == "A":
                    ref = summary["returns"]["AB-A"][task][unit]
                    hit = rates["third_given_loss"]
                    if (ref["returned"], ref["lost"]) != (hit["numerator"], hit["denominator"]):
                        raise ValueError("recovery mismatch")
                yield dict(metric="paths", domain=domain, branch="A-B-A-B", task=task, unit=unit,
                           counts=counts, rates=rates)


def collect(folder, starts, variables):
    summaries = (replication if variables else primary)(folder, raw=folder, starts=starts)
    for start in sorted(starts):
        rows, series = read_block(folder, start, variables)
        for seed, branches in rows.items():
            summary = summaries[seed]
            for name in ("AB", "refresh", "refreshBlock", "AB16" if variables else "delayed"):
                scores = series(branches[name], "A/valid")
                for t in timed(branches[name], scores, summary, name):
                    yield dict(seed=seed, **t)
            if not variables:
                for t in repeated(branches, series, summary):
                    yield dict(seed=seed, **t)


def summarize(records, variables):
    keys = ("metric", "domain", "branch", "task", "unit")
    samples = {}
    for row in records:
        cohort = samples.setdefault(tuple(row[k] for k in keys), {})
        if row["seed"] in cohort:
            raise ValueError("duplicate observation")
        cohort[row["seed"]] = row
    if len(samples) != (4 if variables else 6) * len(TARGETS) * 2:
        raise ValueError("incomplete set of paths")
    for labels, rows in samples.items():
        if set(rows) != set(assignment_study.SEEDS if variables else SEEDS):
            raise ValueError("incomplete cohort")
        example = next(iter(rows.values()))
        if labels[0] == "curve":
            if any(r["examples"] != example["examples"] for r in rows.values()):
                raise ValueError("incompatible clocks")
            stats = {k:paired(rows, lambda r:r[k]) for k in
                     ("minimum", "first_minimum", "auc", "uninterrupted_auc", "end", "every", "regained")}
            stats["examples"] = example["examples"]
        else:
            stats = dict(counts={k:sum(r["counts"][k] for r in rows.values()) for k in example["counts"]},
                         rates={k:paired(rows, lambda r:r["rates"][k]["rate"]) for k in example["rates"]})
        yield dict(zip(keys, labels), **stats)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--variables", action="store_true")
    parser.add_argument("--all", action="store_true", help="per start, without pooling")
    parser.add_argument("--starts", type=int, nargs="+")
    args = parser.parse_args()
    if args.starts and not args.all:
        parser.error("use --all for individual blocks")
    starts = args.starts or (assignment_study.FIRST if args.variables else FIRST)
    rows = collect(args.folder, starts, args.variables)
    for row in rows if args.all else summarize(rows, args.variables):
        print(json.dumps(row, allow_nan=False))


if __name__ == "__main__":
    main()
