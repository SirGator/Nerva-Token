"""Replay a fixed, previously unused mix of names on the saved learning trajectories."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from assistant_run import digest
import dialog_roles
import dialog_word_steps as steps
from recovery import assignment_study as assignments
from recovery import records, variable_records
from recovery.confirmation import PLAN
from recovery.estimates import trajectory
from recovery.score import answers
from recovery.tasks import ALPHABET, WORLDS
from recovery.transfer import (ASSIGNMENT_ARMS, MAIN_ARMS, compare_times, crossed, domain, series,
                               summarize_arm)
from recovery_compile import FIRST

PROTOCOL = "f23fefa27a7840aff42bfb3c65c0cd2a65d2243f"


def store(path, value):
    """Publish only complete measurements, even if a long local run is interrupted."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        pending = Path(tmp)/path.name
        dialog_roles.write(pending, value)
        pending.rename(path)


def parents(folder, first, variables):
    if variables:
        block = assignments.Block(first)
        base, extended = assignments.read_pair(folder, block)
        rows = {s:dict(r, AB16=extended[s]["AB"]) for s, r in base.items()}
        paths = [block.file(folder, k) for k in ("assign", "longer")]
        plan, branches = block.plan, ASSIGNMENT_ARMS
    else:
        paths = [folder/f"study-{first}.json.gz"]
        plan, rows = records.read(paths)
        if first not in FIRST or plan != PLAN or tuple(rows) != tuple(range(first, first+3)):
            raise ValueError("unmatched first grammar block")
        branches = MAIN_ARMS
    identity = {p.name:digest(p) for p in paths}
    return plan, rows, branches, identity


def verify_observations(values, model, cases):
    for epoch, (v, sha) in enumerate(zip(values, model["exports"], strict=True)):
        if (v["epoch"] != epoch or v["sha256"] != sha or v["engine_sha256"] != model["engine"]
                or v["options"] != ["raw", "--response-wait", "2"]):
            raise ValueError("unmatched transfer evaluation")
        answers(v, cases)


def evaluate(models, binary, world, data, branches):
    graph = f"{world.seed}-{world.mapping}"
    out = {}
    for branch in branches:
        stage = data[branch][world.mapping]
        if stage["world"] != asdict(world) or stage["engine"] != digest(binary):
            raise ValueError("use the original model and its training binary")
        cases = crossed(world, domain(branch))
        location = (models/"dose-16"/graph/"AB" if branch == "AB16"
                    else models/graph/branch)
        cache = location/"transfer-mixed.json.gz"
        if not cache.exists():
            values = []
            for epoch, checksum in enumerate(stage["exports"]):
                model = location/f"{epoch}.nvt"
                if digest(model) != checksum:
                    raise ValueError(f"unverified model {model}")
                row = steps.predict(binary, model, cases, ALPHABET, wait=2)
                if digest(model) != checksum:
                    raise ValueError("model changed during frozen evaluation")
                values.append(dict(epoch=epoch, **row))
            verify_observations(values, stage, cases)
            store(cache, values)
            print("probed", world.seed, world.mapping, branch, flush=True)
        out[branch] = dialog_roles.read(cache)
        verify_observations(out[branch], stage, cases)
    return dict(world=asdict(world), observations=out)


def validate(saved, plan, rows, branches, hashes):
    if saved["protocol"] != PROTOCOL or saved["parents"] != hashes:
        raise ValueError("changed mixed-name protocol or source archives")
    repeat, methods, data = {}, set(), {}
    for (s, m), v in zip(product(rows, WORLDS), saved["runs"], strict=True):
        world = plan.world(s, m)
        if v["world"] != asdict(world) or tuple(v["observations"]) != branches:
            raise ValueError("mismatched transfer trial order")
        for arm, seq in v["observations"].items():
            verify_observations(seq, rows[s][arm][m], crossed(world, domain(arm)))
            for obs in seq:
                key = obs["sha256"], obs["questions"]
                if repeat.setdefault(key, obs["outputs"]) != obs["outputs"]:
                    raise ValueError("different responses to identical model and questions")
                methods.add(obs["engine_sha256"])
            data.setdefault(s, {}).setdefault(arm, {})[m] = seq
    if len(methods) != 1:
        raise ValueError("inconsistent native engines")
    return data


def aggregate(plan, rows, tested, variables):
    """Reconstruct validation decisions independently of any mixed-panel response."""
    base_series = variable_records.series if variables else records.series
    records_by_seed = []
    for seed, panels in tested.items():
        worlds = {m:plan.world(seed, m) for m in WORLDS}
        outcomes, original = {}, {}
        work = []
        for label, obs in panels.items():
            task = domain(label)
            pair = rows[seed][label]
            track = series(worlds, obs, task)
            valid = base_series(pair, task+"/valid")
            if label not in ("AB", "AB16", "delayed"):
                original[label] = trajectory(pair, valid, "new-rule")
            outcomes[label] = summarize_arm(pair, track, original.get(label))
            work.extend(row for seq in obs.values() for row in seq)
        costs = dict(calls=len(work), questions=1024*len(work),
                     cpu=sum(t["cpu_s"] for t in work), peak=max(t["peak_rss_kib"] for t in work))
        records_by_seed.append(dict(seed=seed, arms=outcomes, mixed=compare_times(outcomes),
                                    validation=compare_times(original), costs=costs))
        print("verified mixed-name transfer", seed, flush=True)
    return records_by_seed

def block(folder, output, first, *, variables=False, models=None, binary=None, jobs=1):
    if (models is None) != (binary is None):
        raise ValueError("use both a binary and the local model root or neither")
    plan, rows, branches, hashes = parents(folder, first, variables)
    path = output/f"mixed-{first}.json.gz"
    if binary and not path.exists():
        with ThreadPoolExecutor(jobs) as pool:
            jobs_by_world = [pool.submit(evaluate, models, binary, plan.world(s, m), rows[s], branches)
                             for s, m in product(rows, WORLDS)]
            runs = [job.result() for job in jobs_by_world]
        raw = dict(protocol=PROTOCOL, parents=hashes, runs=runs)
        validate(raw, plan, rows, branches, hashes)
        store(path, raw)
    saved = dialog_roles.read(path)
    measured = validate(saved, plan, rows, branches, hashes)
    expected = dict(protocol=PROTOCOL, variables=variables, parents=hashes, sha256=digest(path),
                    results=aggregate(plan, rows, measured, variables))
    summary = output/f"transfer-{first}.json.gz"
    if not summary.exists() and binary:
        store(summary, expected)
    if dialog_roles.read(summary) != expected:
        raise ValueError("different results in mixed transfer test")
    print("verified", summary, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="directory with the original training archives")
    parser.add_argument("--output", type=Path, help="supplement directory, defaults to folder")
    parser.add_argument("--models", type=Path)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--starts", type=int, nargs="+")
    parser.add_argument("--variables", action="store_true")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    allowed = assignments.FIRST if args.variables else FIRST
    starts = args.starts or allowed
    if (args.jobs < 1 or len(starts) != len(set(starts))
            or not (set(starts) <= set(allowed) or args.variables and starts == [assignments.PRACTICE])):
        parser.error("check jobs, grammar and distinct blocks")
    for start in starts:
        block(args.folder, args.output or args.folder, start, variables=args.variables,
              models=args.models, binary=args.binary, jobs=args.jobs)


if __name__ == "__main__":
    main()
