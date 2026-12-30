"""Agreement at the first qualifying validation pair and separate mixed-pair learning curves."""
from argparse import ArgumentParser
import json
from pathlib import Path

from assistant_run import digest
import dialog_roles
from recovery import assignment_study as assignments
from recovery.confirmation import SEEDS, SOURCES
from recovery.history import grid
from recovery.schedule import BATCH
from recovery.score import answers, fields
from recovery.tasks import WORLDS
from recovery.transfer import ASSIGNMENT_ARMS, MAIN_ARMS, crossed, domain
from recovery_compile import FIRST, joined as primary
from recovery_assignment_compile import joined as replication
from recovery_results import paired
from recovery_transfer import PROTOCOL, parents, validate

TRAINING = "ae583f6389a89c6a87726f587718945393ca75a8"


def cases(folder, seed, variables, branch, m, epoch):
    allowed = assignments.FIRST + (assignments.PRACTICE,) if variables else FIRST
    start = next((s for s in allowed if seed == s or (s != assignments.PRACTICE and s < seed < s+3)), None)
    if start is None or m not in WORLDS:
        raise ValueError("unassigned transfer trial")
    plan, rows, branches, hashes = parents(folder, start, variables)
    if branch not in branches or not 0 <= epoch <= plan.epochs:
        raise ValueError("unknown transfer branch or time")
    raw = dialog_roles.read(folder/f"mixed-{start}.json.gz")
    obs = validate(raw, plan, rows, branches, hashes)[seed][branch][m][epoch]
    model = rows[seed][branch][m]
    data = model["curve"]
    phase = model["arm"]["lesson"]
    update = grid(phase, int(data[-1]["update"]), plan.epochs)[epoch]
    state = next(v["phase"] for v in data if int(v["update"]) >= update) if epoch else "initial"
    topic = domain(branch)
    qs = crossed(plan.world(seed, m), topic)
    for q, y in zip(qs, answers(obs, qs), strict=True):
        group = [seed, topic, "mixed-test", "rule", q.left, q.right]
        yield dict(experiment="mixed-assignments" if variables else "mixed-transfer",
                   revision=TRAINING, seed=seed, world=m, arm=branch, phase=phase,
                   learning_phase=state, epoch=epoch, update=update, examples=update*BATCH,
                   targets=update*BATCH*2, checkpoint=obs["sha256"], split="mixed-test",
                   group=group, domain=topic, kind="rule", id=group+[q.index, m],
                   intervention="native", dose=0, prompt=q.prompt, target=q.answer, raw=y,
                   practice=seed == assignments.PRACTICE, **fields(y, q.answer))


def joined(folder, variables=False):
    """Check all blocks against the published parent and validation estimates."""
    reference = (replication if variables else primary)(folder, raw=folder)
    starts = assignments.FIRST if variables else FIRST
    rows = {}
    for start in starts:
        trial = dialog_roles.read(folder/f"transfer-{start}.json.gz")
        sources = ("assign", "longer") if variables else ("study",)
        hashes = {name:digest(folder/name) for name in (f"{k}-{start}.json.gz" for k in sources)}
        if (trial["protocol"] != PROTOCOL or trial["variables"] is not variables
                or trial["parents"] != hashes or trial["sha256"] != digest(folder/f"mixed-{start}.json.gz")):
            raise ValueError("unmatched transfer files")
        for seed, row in zip(range(start, start+3), trial["results"], strict=True):
            if (row["seed"] != seed or seed in rows
                    or tuple(row["arms"]) != (ASSIGNMENT_ARMS if variables else MAIN_ARMS)
                    or reference[seed]["d2"]["wait"] != row["validation"]["wait"]):
                raise ValueError("unmatched validation contrast")
            for src in SOURCES:
                if row["validation"]["by_source"][src] != reference[seed]["d2"]["by_source"][src]["wait"]:
                    raise ValueError("unmatched source contrast")
                for lesson in ("old", "unseen", "untrained"):
                    a = row["arms"][f"{src}-early-{lesson}"]["validation"]
                    b = reference[seed]["short"][src][lesson]
                    if any(a[k] != b[k] for k in ("first_epoch", "examples", "observed")):
                        raise ValueError("different validation timing")
            rows[seed] = row
    if tuple(rows) != (assignments.SEEDS if variables else SEEDS):
        raise ValueError("incomplete transfer cohort")
    return rows


def rate(sample, event):
    """Keep unconditional and conditional denominators explicit."""
    result = paired(sample, event)
    result["successes"] = result["positive"]
    return result


def arm_summary(sample):
    result = {k:paired(sample, lambda r:r[k]) for k in
              ("start", "end", "group_start", "groups", "auc", "group_auc")}
    result["initial"] = rate(sample, lambda r:r["hits"][0])
    result["last"] = rate(sample, lambda r:r["hits"][-1])
    for unit in ("items", "transitions"):
        result[unit] = paired(sample, lambda r:r[unit]["rate"])
    for t in ("first_by_name", "last_by_name"):
        result[t] = {key:paired(sample, lambda r:r[t][key][0]/r[t][key][1]) for key in
                     ("plain_left", "plain_right", "double_left", "double_right")}
    if all("validation" in r for r in sample.values()):
        qualified = {s:r for s, r in sample.items() if r["validation"]["observed"]}
        result.update(
            validation=rate(sample, lambda r:r["validation"]["observed"]),
            mixed=rate(sample, lambda r:r["observed"]),
            at_validation=rate(qualified, lambda r:r["at_validation"]["both"]),
            through_end=rate(qualified, lambda r:r["at_validation"]["durable"]),
            joint=rate(sample, lambda r:bool(r["at_validation"]["both"])),
            joint_end=rate(sample, lambda r:bool(r["at_validation"]["durable"])),
            examples=paired(sample, lambda r:r["examples"]),
            difference=paired(sample, lambda r:r["examples"]-r["validation"]["examples"]))
    elif any("validation" in r for r in sample.values()):
        raise ValueError("missing validation histories")
    return result


def report(rows, variables=False):
    if set(rows) != set(assignments.SEEDS if variables else SEEDS):
        raise ValueError("transfer estimates require the complete registered cohort")
    arms = {label:arm_summary({s:r["arms"][label] for s, r in rows.items()})
            for label in (ASSIGNMENT_ARMS if variables else MAIN_ARMS)}
    costs = {k:sum(r["costs"][k] for r in rows.values()) for k in ("calls", "questions", "cpu")}
    costs["peak"] = max(r["costs"]["peak"] for r in rows.values())
    return dict(n=len(rows), arms=arms, costs=costs,
                validation=paired(rows, lambda r:r["validation"]["wait"]),
                mixed=paired(rows, lambda r:r["mixed"]["wait"]),
                by_source={src:paired(rows, lambda r:r["mixed"]["by_source"][src]) for src in SOURCES},
                difference=paired(rows, lambda r:r["mixed"]["wait"]-r["validation"]["wait"]))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--variables", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--all", action="store_true")
    group.add_argument("--cases", type=int)
    parser.add_argument("--world", choices=WORLDS)
    parser.add_argument("--arm")
    parser.add_argument("--epoch", type=int)
    args = parser.parse_args()
    if args.cases is not None:
        epoch = 16 if args.epoch is None else args.epoch
        for row in cases(args.folder, args.cases, args.variables, args.arm or "AB",
                         args.world or "12", epoch):
            print(json.dumps(row, allow_nan=False))
        return
    if args.world or args.arm or args.epoch is not None:
        parser.error("select an individual start with --cases")
    rows = joined(args.folder, args.variables)
    if args.all:
        for record in rows.values():
            print(json.dumps(record, allow_nan=False))
    else:
        print(json.dumps(report(rows, args.variables), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
