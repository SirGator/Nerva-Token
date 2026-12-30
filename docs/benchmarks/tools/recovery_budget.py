"""Audit exposure and host work in a recovery study using only the archived counters."""
from argparse import ArgumentParser
from collections import Counter
import json
from math import isclose, isfinite
from pathlib import Path

from assistant_run import digest
import dialog_roles
from recovery import assignment_study
from recovery.compile import measured_calls
from recovery.confirmation import SOURCES
from recovery.output import PROTOCOL as OUTPUT, stages as output_stages
from recovery.schedule import BATCH
from recovery_assignment_compile import joined as replication
from recovery_assignment_cells import PROTOCOL as ASSIGNMENT_CELLS
from recovery_compile import FIRST, joined as primary
from recovery_grid import audit_curve
from recovery_lineage import read_block
from recovery_spelling import PROTOCOL as SPELLING, arms as spelling_arms
from recovery_transfer import PROTOCOL


def count(calls, *, answers):
    result = Counter()
    for c in calls:
        durations = (c["cpu_s"], c["elapsed_s"])
        peak = c["peak_rss_kib"]
        if not all(isfinite(x) and x >= 0 for x in durations) or type(peak) is not int or peak < 0:
            raise ValueError("invalid measured cost")
        if answers:
            text = c["outputs"]
            if not isinstance(text, str) or not text or len(text) % 2:
                raise ValueError("incomplete two-symbol answer")
            result["answers"] += len(text)//2
        result.update(calls=1, cpu_s=c["cpu_s"], elapsed_s=c["elapsed_s"])
        result["peak_rss_kib"] = max(result["peak_rss_kib"], peak)
    if not result:
        raise ValueError("missing measurements")
    return result


def merge(rows):
    combined = Counter()
    peak = 0
    for row in rows:
        combined.update(row)
        peak = max(peak, row["peak_rss_kib"])
    combined["peak_rss_kib"] = peak
    return combined


def exposure(r):
    ticks = audit_curve(r)
    if len(r["freeze"]) != len(ticks):
        raise ValueError("missing timed export")
    last = r["curve"][-1]
    result = Counter({k:int(last[k]) for k in ("update", "targets", "transitions")})
    result["examples"] = BATCH * result["update"]
    result.update(r["exposure"])
    kinds = ("rule", "fact", "alias", "alias-fact", "outside")
    if (sum(result[k] for k in kinds) != result["examples"]
            or result["same"] + result["opposed"] > result["examples"]
            or any(type(x) is not int or x < 0 for x in result.values())):
        raise ValueError("unbalanced exposure")
    return result


def matched(arms):
    """Check all short arms per start and world, before any averaging."""
    if arms["refresh"] != arms["refreshBlock"]:
        raise ValueError("different rehearsal content")
    for src in SOURCES:
        old, unseen, untrained = (arms[f"{src}-early-{k}"] for k in ("old","unseen","untrained"))
        for k in ("examples", "targets", "transitions", "ticks", "rule", "alias"):
            if not old[k] == unseen[k] == untrained[k]:
                raise ValueError("different short doses")
        n = old["examples"]
        if (not n or 2*old["rule"] != n or old["same"] != n or old["name"] != n
                or unseen["cue"] != n or old["cue"] != n or untrained["cue"]
                or any(z[k] for z in (unseen, untrained) for k in ("same", "opposed", "name"))
                or any(z["alias"] + z["rule"] != n for z in (old, unseen, untrained))):
            raise ValueError("unexpected A repetition")


def extra(folder, start, variables, n):
    raw = folder/f"mixed-{start}.json.gz"
    record = dialog_roles.read(folder/f"transfer-{start}.json.gz")
    mixed = dialog_roles.read(raw)
    source = ("assign", "longer") if variables else ("study",)
    inputs = {p.name:digest(p) for p in (folder/f"{k}-{start}.json.gz" for k in source)}
    value = count(measured_calls(mixed), answers=True)
    work = [r["costs"] for r in record["results"]]
    branches = 15 if variables else 19
    if (record["sha256"] != digest(raw) or record["protocol"] != PROTOCOL
            or mixed["protocol"] != PROTOCOL or record["parents"] != inputs or mixed["parents"] != inputs
            or record["variables"] != variables or value["calls"] != n*branches*2*17
            or len(work) != n or sum(c["calls"] for c in work) != value["calls"]
            or sum(c["questions"] for c in work) != value["answers"]
            or max(c["peak"] for c in work) != value["peak_rss_kib"]
            or not isclose(sum(c["cpu"] for c in work), value["cpu_s"], rel_tol=1e-10)
            or value["answers"] != value["calls"]*1024):
        raise ValueError("unmatched transfer costs")
    output = {"mixed":value}
    spelling = dialog_roles.read(folder/f"spelling-{start}.json.gz")
    costs = count(measured_calls(spelling), answers=True)
    if (spelling["protocol"] != SPELLING or spelling["variables"] != variables
            or spelling["parents"] != {**inputs, raw.name:record["sha256"]}
            or costs["calls"] != n*2*len(spelling_arms(variables))
            or costs["answers"] != costs["calls"]*2048):
        raise ValueError("unmatched spelling costs")
    output["spelling"] = costs
    states = dialog_roles.read(folder/f"output-{start}.json.gz")
    sources = ("spelling", "frozen" if variables else "probes")
    parents = {p.name:digest(p) for p in (folder/f"{k}-{start}.json.gz" for k in sources)}
    timing = count(measured_calls(states), answers=True)
    if (states["protocol"] != OUTPUT or states["variables"] != variables
            or states["parents"] != parents or timing["calls"] != n*2*len(output_stages(variables))
            or timing["answers"] != timing["calls"]*736):
        raise ValueError("unmatched output measurements")
    output["output"] = timing
    records = dialog_roles.read(folder/f"cells-{start}.json.gz")
    output["cells"] = count(measured_calls(records), answers=True)
    if variables:
        # Per world 33 calibration runs and two repetitions on 576 validation
        # cases, plus two sets of eleven interventions and two native repeats.
        if (records["protocol"] != ASSIGNMENT_CELLS
                or records["parent"] != inputs[f"assign-{start}.json.gz"]
                or records["engine"] != dialog_roles.read(folder/f"frozen-{start}.json.gz")["engine"]
                or output["cells"]["calls"] != n*2*(35+24)
                or output["cells"]["answers"] != n*2*(35*576+24*3328)):
            raise ValueError("unmatched assignment cell probes")
    else:
        if tuple(records["seeds"]) != tuple(range(start, start+n)):
            raise ValueError("unmatched cell probes")
        if output["cells"]["calls"] != n*2*(2+2*11):
            raise ValueError("unmatched number of cell measurements")
    return output

def verify(costs, work, train):
    """Independently sum raw measurements against the per-start records."""
    learn = work["train"]
    regular = merge(work[k] for k in ("train", "export", "score"))
    frozen = merge(row for label, row in work.items() if label not in ("train", "export", "score"))
    expected = dict(training_runs=learn["calls"], measurements=work["score"]["calls"],
                    cpu=regular["cpu_s"], cpu_training=learn["cpu_s"], probe_runs=frozen["calls"],
                    cpu_probes=frozen["cpu_s"], **{k:train[k] for k in ("targets", "update", "transitions")})
    if (set(costs[0]) != set(expected) | {"peak"}
            or max(r["peak"] for r in costs) != max(regular["peak_rss_kib"], frozen["peak_rss_kib"])
            or any(not isclose(sum(r[k] for r in costs), v, rel_tol=1e-10) for k,v in expected.items())):
        raise ValueError("published costs and observations differ")


def budget(folder, starts, variables=False, supplements=True):
    summary = (replication if variables else primary)(folder, raw=folder, starts=starts)
    activity, allocations, times = {}, {}, {}
    streams = ("frozen",) if variables else ("probes", "checks")
    for start in starts:
        rows, _ = read_block(folder, start, variables)
        records, block = [], Counter()
        for row in rows.values():
            for world in ("12", "21"):
                doses = {k:exposure(r[world]) for k,r in row.items()}
                matched(doses)
                for k, dose in doses.items():
                    r = row[k][world]
                    records.append(r)
                    block.update(dose)
                    allocations.setdefault(k, Counter()).update(dose)
                    times.setdefault(k, []).append(r["costs"])
        work = dict(train=count((r["costs"] for r in records), answers=False),
                    export=count((t for r in records for t in r["freeze"]), answers=False),
                    score=count((v for r in records for vs in r["observations"].values() for v in vs),
                                answers=True))
        for kind in streams:
            data = dialog_roles.read(folder/f"{kind}-{start}.json.gz")
            work[kind] = count(measured_calls(data), answers=True)
        verify([summary[s]["costs"] for s in rows], work, block)
        if supplements:
            work.update(extra(folder, start, variables, len(rows)))
        for kind, calls in work.items():
            activity.setdefault(kind, []).append(calls)
    cpu = {k:merge(value) for k,value in activity.items()}
    training = Counter()
    for arm, dose in allocations.items():
        training.update(dose)
        if len(times[arm]) != 2*len(summary):
            raise ValueError("incomplete branch")
    return dict(n=len(summary), starts=sorted(summary), variables=variables, supplements=supplements,
                exposure=training, work=cpu, total=merge(cpu.values()),
                arms={k:dict(exposure=dose, train=count(times[k], answers=False))
                      for k, dose in allocations.items()})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--starts", type=int, nargs="+")
    parser.add_argument("--variables", action="store_true")
    parser.add_argument("--core", action="store_true", help="omit separate transfer, spelling and cell studies")
    args = parser.parse_args()
    starts = args.starts or (assignment_study.FIRST if args.variables else FIRST)
    print(json.dumps(budget(args.folder, starts, args.variables, not args.core),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
