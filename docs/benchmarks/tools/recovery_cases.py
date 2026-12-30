"""Expand any one diagnostic panel with original case IDs, complete drives and native outputs."""
from argparse import ArgumentParser
from dataclasses import asdict
from itertools import chain
import json
from pathlib import Path

from dialog_word_steps import sha
from recovery.assessment import read_diagnostics
from recovery.behavior import TIMING, both
from recovery.compile import TAGS
from recovery.confirmation import PLAN, SEEDS
from recovery.contrasts import final_names, retrieval, variants
from recovery.frozen import Request, drive
from recovery.history import arms, sequence
from recovery.paired_cells import calibration_panel
from recovery.records import read
from recovery.schedule import BATCH
from recovery.score import answers, fields, panel
from recovery.tasks import WORLDS, World

VERSION = "f1eb83e7ab11d5d199c23de4d46db008e28be27e"
UNDEFINED = {"no-link", "unrelated", "contradiction"}


def select(record, stage, condition, dose=None, draw=None):
    """Select exactly one recorded experiment. Reconstruct the physical inputs independently."""
    kind, split = record["kind"], record["split"]
    w = World(**record["world"])
    requests, prelude = None, ""
    if kind == "paired-cells":
        if dose is not None or draw is not None:
            raise ValueError("use the prespecified mask name")
        if condition in ("check-r", "check-f"):
            if stage!="A":
                raise ValueError("the selection is checked on A")
            split = "valid"
            cases = calibration_panel(w)
            obs = record["checks"][condition[-1]]
            label = "all-"+condition[-1]
        else:
            cases = both(w,split)
            obs = record["observations"][stage][condition]
            label = condition
        obs = dict(obs,dose=len(record["masks"][label]))
    elif kind == "robustness":
        cases = both(w, split)
        if condition == "calibration":
            if stage != "A" or dose is not None:
                raise ValueError("calibration is on A only, use draw for a cell ID")
            split = "valid"
            cases = w.panel("A", split, ("fact",)) + w.panel("A", "novel-valid", ("rule",))
            mark = record["calibration"]
            original = mark["reference"] if draw is None else mark["probes"][str(draw)]
            obs = dict(original, draw=draw, dose=int(draw is not None))
        elif condition == "release":
            obs = record["results"][stage]["release"]
        else:
            rows = record["results"][stage]["observations"]
            matches = [r for r in rows if r["kind"] == condition
                       and (dose is None or r["dose"] == dose) and (draw is None or r["draw"] == draw)]
            if len(matches) != 1:
                raise ValueError("specify a unique kind, dose and draw")
            obs, = matches
        if dose is not None and dose != obs.get("dose"):
            raise ValueError("no dose in this condition")
        if draw is not None and draw != obs.get("draw"):
            raise ValueError("no draw in this condition")
    else:
        if dose is not None or draw is not None:
            raise ValueError("only robustness uses dose and draw")
        group = record["observations"][stage]
        if kind == "final":
            if condition != "doubled":
                raise ValueError("use doubled for the final panel")
            obs = group
            cases = final_names(w, obs["domain"], split)
        else:
            obs = group[condition]
            if kind == "signals":
                cases = w.panel("A","train")[:32*24] if condition == "train" else panel(w,"A",split)
                if condition == "train":
                    split = "train"
            elif kind == "reconstruction":
                cases = variants(w, split)[condition]
            elif kind == "retrieval":
                cases = both(w, split)
                if condition in TIMING:
                    requests = retrieval(w, cases, condition)
                elif condition == "no-learning":
                    rows = sequence(w, PLAN, arms(PLAN)["AB"])
                    prelude = "".join(drive(q.prompt, 2, q.answer[0]) for q in chain.from_iterable(rows))
            else:
                raise ValueError("unsupported diagnostic")
    if requests is None:
        requests = [Request(q.prompt) for q in cases]
    if sha(prelude + "".join(r.wire() for r in requests)) != obs["requests"]:
        raise ValueError("wire input differs from archived request")
    return cases, requests, obs, split


def expand(row, record, stage, condition, *, dose=None, draw=None):
    w = World(**record["world"])
    kind = record["kind"]
    cases, requests, obs, split = select(record, stage, condition, dose, draw)
    initial = stage in ("initial", "C0")
    model = row["A" if initial else stage][w.mapping]
    step = 0 if initial else int(model["curve"][-1]["update"])
    epoch = 0 if initial else PLAN.epochs
    if obs["sha256"] != model["exports"][epoch] or record["engine"] != obs["engine"]:
        raise ValueError("wrong checkpoint or diagnostic instrument")
    amount = obs.get("dose")
    if kind == "retrieval":
        if condition.startswith("pause"):
            amount = requests[0].pause
        elif condition.startswith("wait"):
            amount = requests[0].wait
    common = dict(experiment="confirmation", revision=VERSION, seed=w.seed, world=w.mapping,
                  arm=stage, phase="initial" if initial else model["arm"]["lesson"],
                  learning_phase="initial" if initial else model["curve"][-1]["phase"],
                  epoch=epoch, update=step, examples=step*BATCH, targets=step*BATCH*2,
                  checkpoint=obs["sha256"], engine=obs["engine"], probe=kind,
                  intervention=condition, dose=amount, draw=obs.get("draw"),
                  options=obs["opts"], donor=obs.get("donor"), requests=obs["requests"])
    if kind == "paired-cells":
        common.update(sources=record["ids"],experiment="paired-cells")
    n = (len(panel(w, "A", split)) if kind in ("retrieval", "robustness", "paired-cells")
         and condition not in ("calibration", "check-r", "check-f") else None)
    defined = condition not in UNDEFINED
    response = answers(obs, cases)
    for i, (q, req, output) in enumerate(zip(cases, requests, response, strict=True)):
        domain = obs.get("domain", "B" if n is not None and i >= n else "A")
        if condition.startswith("cross-"):
            domain = condition[6:]
        part = split if q.left in w.names(domain) else "novel-" + split
        if kind == "final":
            part = "doubled-" + split
        tag = [w.seed, domain, part, q.kind, q.left, q.right]
        data = dict(**common, domain=domain, split=part, kind=q.kind, group=tag,
                    id=tag + [q.index,w.mapping], prompt=q.prompt, supplied=asdict(req),
                    raw=output, target=q.answer if defined else None,
                    reference=q.answer, matches_reference=output==q.answer)
        if defined:
            data.update(fields(output, q.answer))
        if kind == "signals" and condition == "evaluation":
            data.update(margin=obs["margin"][i], stop_margin=obs["stop_margin"][i],
                        binary=obs["correct_digit_preference"][i],
                        decoder={k:col[0][i] for k,col in record["predictions"].items()
                                 if k.split("-")[-1] == stage})
        yield data


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("world", choices=WORLDS)
    parser.add_argument("probe", choices=sorted(set(TAGS)|{"paired-cells"}))
    parser.add_argument("stage")
    parser.add_argument("condition")
    parser.add_argument("--dose", type=float)
    parser.add_argument("--draw", type=int)
    parser.add_argument("--prompt")
    args = parser.parse_args()
    start = SEEDS[(args.seed-SEEDS[0])//3*3]
    _, table = read([args.folder/f"study-{start}.json.gz"], seeds=[args.seed])
    tag = {"robustness":"probes", "signals":"probes", "paired-cells":"cells"}.get(args.probe, "checks")
    record = read_diagnostics([args.folder/f"{tag}-{start}.json.gz"])[args.seed][args.probe][args.world]
    found = False
    for data in expand(table[args.seed], record, args.stage, args.condition,
                       dose=args.dose, draw=args.draw):
        if args.prompt is None or data["prompt"] == args.prompt:
            print(json.dumps(data, ensure_ascii=False, allow_nan=False))
            found = True
    if not found:
        parser.error("no matching question")


if __name__ == "__main__":
    main()
