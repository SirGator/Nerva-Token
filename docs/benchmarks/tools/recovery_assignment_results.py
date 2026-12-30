"""Report both assignment doses. Only the eight-pass dose has relearning trials."""
from argparse import ArgumentParser
from dataclasses import asdict
import json
from pathlib import Path

from recovery.assignment_probes import domain, instructions, stages
from recovery.assignment_study import BRANCHES, FIRST, PRACTICE, SEEDS, Block, read_pair
from recovery.records import expand
from recovery.schedule import BATCH
from recovery.score import answers, fields
from recovery.tasks import WORLDS
from recovery.variables import Program
from recovery_assignment_compile import joined
from recovery_assignment_probes import read_probes
from recovery_cases import VERSION as INSTRUMENT
from recovery_results import paired, paired_contrasts, select

TRAINING = "ae583f6389a89c6a87726f587718945393ca75a8"


def longer(rows):
    a = select(rows, "acquired")
    learned = select(a, "learned_b")
    both = select(learned, "transfer")
    return dict(acquired=len(a), learned_b=len(select(rows, "learned_b")),
                both_acquired=len(learned), acquired_lost_and_b=len(select(learned, "lost")),
                retained_and_b=len(both), above_half=2*len(both)>len(a),
                d1=paired(rows, lambda r:r["d1"]["items"]),
                jointly=paired(rows, lambda r:r["d1"]["items_joint"]),
                learned=paired(learned, lambda r:r["d1"]["items"]),
                close=paired(rows, lambda r:r["d1"]["strata"]["within_half"]["difference"]),
                starts=[dict(seed=s, d1=r["d1"]["items"], **r["eligible"])
                        for s, r in sorted(rows.items())])


def difference(a, b):
    return None if a is None or b is None else a - b


def report(rows):
    if set(rows) != set(SEEDS):
        raise ValueError("the assignment report requires all independent starts")
    delta = paired(rows, lambda r:difference(r["longer"]["d1"]["items"], r["d1"]["items"]))
    return dict(eight=paired_contrasts(rows), sixteen=longer({s:r["longer"] for s, r in rows.items()}),
                sixteen_minus_eight=delta)


def frozen_cases(w, probe, observation, models):
    """Keep the original question as well as the actual timing and possible donor."""
    rec = models[probe.model]
    changed = probe.name.startswith("repeated/")
    target = domain(probe.model) if changed else "A"
    last = rec["curve"][-1]
    step = int(last["update"])
    outputs = answers(observation, probe.cases)
    if rec["final"] != observation["sha256"]:
        raise ValueError("unmatched assignment checkpoint")
    driven = probe.drive_only.count("\n")
    for i, (q, req, raw) in enumerate(zip(probe.cases, probe.requests(w), outputs, strict=True)):
        split = "test" if q.left in w.names(target) else "novel-test"
        if changed:
            split = "doubled-test"
        group = [w.seed, target, split, q.kind, q.left, q.right]
        dose = req.pause if probe.timing.startswith("pause") else req.wait if probe.timing else None
        yield dict(experiment="assignments", revision=INSTRUMENT, seed=w.seed, world=w.mapping,
                   arm=probe.model, domain=target, phase=rec["arm"]["lesson"],
                   learning_phase=last["phase"], epoch=rec["plan_spec"]["epochs"],
                   update=step, examples=step*BATCH, targets=step*BATCH*2, checkpoint=rec["final"],
                   split=split, kind=q.kind, group=group, id=group+[q.index, w.mapping],
                   intervention=probe.name, dose=dose, driven_examples=driven,
                   requests=observation["requests"], donor=observation.get("donor"),
                   parameters=probe.groups, engine=observation["engine"], supplied=asdict(req),
                   prompt=q.prompt, raw=raw, target=q.answer, **fields(raw, q.answer),
                   margin=observation["margin"][i] if probe.states else None)


def cases(folder, seed, arm, m, probe=None):
    block = Block(PRACTICE if seed == PRACTICE else next(i for i in FIRST if seed in Block(i).seeds))
    base, more = read_pair(folder, block)
    if probe:
        w = block.plan.world(seed, m)
        data, _ = read_probes(folder, block, base, more)
        models = stages(base[seed], more[seed], m)
        for item in instructions(block, w, models):
            if item.name == probe:
                yield from frozen_cases(w, item, data[seed][m][probe], models)
                return
        raise ValueError("unknown frozen assignment probe")
    rec = (more[seed]["AB"] if arm == "AB16" else base[seed][arm])[m]
    for entry in expand(rec, experiment="assignments", revision=TRAINING, world_type=Program):
        yield dict(entry, arm=arm, b_passes=rec["plan_spec"]["b_passes"])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="directory with the eight summary archives")
    parser.add_argument("--raw", type=Path, help="raw archives, by default beside the summaries")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--all", action="store_true", help="full per-start results as JSON Lines")
    group.add_argument("--cases", type=int, choices=(*SEEDS, PRACTICE), help="expand individual cases")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--arm", choices=(*BRANCHES, "AB16"), help="native branch (default AB)")
    selection.add_argument("--probe", help="frozen condition such as drive/AB16 or AB/pause4")
    parser.add_argument("--prompt", help="exact question within a case export")
    parser.add_argument("--world", choices=WORLDS, default="12")
    args = parser.parse_args()
    folder = args.raw or args.folder
    if args.cases:
        found = False
        for record in cases(folder, args.cases, args.arm or "AB", args.world, args.probe):
            if args.prompt is None or record["prompt"] == args.prompt:
                print(json.dumps(dict(record, practice=args.cases == PRACTICE), allow_nan=False))
                found = True
        if not found:
            parser.error("no matching question")
        return
    if args.arm or args.probe or args.prompt:
        parser.error("branch and question selection require --cases")
    rows = joined(args.folder, raw=folder)
    if args.all:
        for row in rows.values():
            print(json.dumps(row, allow_nan=False))
    else:
        print(json.dumps(report(rows), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
