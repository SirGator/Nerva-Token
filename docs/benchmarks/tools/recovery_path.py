"""Trace one explicitly selected failure and its opposite query in both worlds."""
from argparse import ArgumentParser
from dataclasses import asdict
from math import dist, isfinite
from pathlib import Path

from assistant_run import digest
import dialog_roles
from recovery.assessment import read_diagnostics
from recovery.confirmation import PLAN, SEEDS
from recovery.frozen import Request, invoke, run
from recovery.records import read, series
from recovery.score import answers, panel
from recovery.tasks import ALPHABET, WORLDS

SEED = SEEDS[0]
STAGES = ("initial", "A", "AB", "AB-early-unseen", "AB-A", "continueA", "delayed")
STIMULI = (None, "targeted", "matched")
CORE = range(46, 78)


def example(row):
    """First opposed test query lost from a previously complete novel A group in the first start."""
    before, after = series(row["AB"], "A/test").values()
    for q in PLAN.world(SEED, "12").panel("A", "novel-test", ("rule",)):
        if q.index not in range(2, 6) or not before["new-rule"].groups[q.left, q.right]:
            continue
        for m in WORLDS:
            if not after["new-rule"].items[m,q.left,q.right,q.index]:
                return m, q.left, q.right, q.index
    raise ValueError("no previously complete group with a lost switch")


def parse(raw, prompt):
    rows = raw.decode("ascii").splitlines()
    ticks, x, y = map(int, rows[-1].split())
    if ticks != len(prompt)+3 or len(rows) != ticks+1 or not (0 <= x < 23 and 0 <= y < 23):
        raise ValueError("inconsistent free answer")
    response = ALPHABET[x] + ALPHABET[y]
    data = []
    for i, (line, event) in enumerate(zip(rows[:-1], [*prompt, None, None, response[0]], strict=True), 1):
        tag, t, l1, *cells = line.split()
        scalars = list(map(float, [l1, *cells]))
        if (tag != "tick" or int(t) != i or len(cells) != 78 or scalars[0] < 0
                or not all(map(isfinite, scalars))):
            raise ValueError("invalid trajectory")
        data.append(dict(tick=i, drive=event, trace_l1=scalars[0], activity=scalars[1:]))
    return response, data


def capture(binary, file, case, opts, expected):
    import numpy as np

    raw, _ = invoke(binary, file, "path", opts, Request(case.prompt).wire())
    output, path = parse(raw, case.prompt)
    info, (a, b, states) = run(binary, file, [case], opts=opts, states=True)
    if (output != expected or output != info["outputs"]
            or not np.array_equal(states[0], np.array(path[-2]["activity"], dtype=np.float32))):
        raise ValueError("trace differs from native answer or frozen state")
    first = a[0].astype(float).tolist()
    digit = ALPHABET.index(case.answer[0])
    rival = max((i for i in range(len(first)) if i != digit), key=first.__getitem__)
    return dict(case=asdict(case), answer=output, first=first, second=b[0].astype(float).tolist(),
                rival=ALPHABET[rival], margin=first[digit]-first[rival], trajectory=path)


def recorded(data, m, stage, condition):
    base = data["robustness"][m]
    if condition is None:
        return None, []
    if stage not in ("A", "AB"):
        raise ValueError("cell interventions require A or AB")
    rows = base["results"][stage]["observations"]
    obs, = (r for r in rows if r["kind"] == condition and r["draw"] == 0 and r["dose"] == 1)
    return obs, obs["opts"]


def trace(folder, binary, row, instruments):
    m0, left, right, index = example(row)
    traces = []
    for m in WORLDS:
        world = PLAN.world(SEED, m)
        cases = panel(world, "A", "test")
        ids = [i for i, q in enumerate(cases) if q.kind == "rule" and (q.left,q.right)==(left,right)
               and q.index in (index, index ^ 1)]
        if len(ids) != 2 or cases[ids[0]].answer == cases[ids[1]].answer:
            raise ValueError("missing opposed questions")
        for stage in STAGES:
            name, epoch = ("A",0) if stage == "initial" else (stage,PLAN.epochs)
            model = row[name][m]
            file = folder / f"{SEED}-{m}" / name / f"{epoch}.nvt"
            sha = digest(file)
            if sha != model["exports"][epoch]:
                raise ValueError("mismatched model")
            native = model["observations"]["A/test"][0 if epoch == 0 else -1]
            for condition in STIMULI if stage in ("A","AB") else (None,):
                obs, opts = recorded(instruments, m, stage, condition)
                if obs is None:
                    outputs = answers(native, cases)
                else:
                    if obs["sha256"] != sha:
                        raise ValueError("mismatched ablation")
                    outputs = answers(obs, cases + panel(world, "B", "test"))
                paths = [capture(binary, file, cases[i], opts, outputs[i]) for i in ids]
                first, second = paths
                separation = [dist([x["activity"][i] for i in CORE],[y["activity"][i] for i in CORE])
                              for x,y in zip(first["trajectory"], second["trajectory"], strict=True)]
                if any(separation[:-5]):
                    raise ValueError("divergent states before the first differing input")
                traces.append(dict(world=m, stage=stage, checkpoint=sha, intervention=condition or "native",
                                   options=opts, questions=paths, separation=separation))
    return dict(seed=SEED, example=[m0,left,right,index], engine=digest(binary), traces=traces)

def verify(data, row, instruments):
    if data["seed"] != SEED or data["example"] != list(example(row)):
        raise ValueError("unexpected example")
    _, left, right, index = data["example"]
    expected = {(m, name, condition or "native") for m in WORLDS for name in STAGES
                for condition in (STIMULI if name in ("A","AB") else (None,))}
    for record in data["traces"]:
        m, stage, condition = (record[k] for k in ("world", "stage", "intervention"))
        expected.remove((m,stage,condition))
        w = PLAN.world(SEED, m)
        name, epoch = ("A",0) if stage == "initial" else (stage,PLAN.epochs)
        original = row[name][m]
        if record["checkpoint"] != original["exports"][epoch]:
            raise ValueError("mismatched export")
        obs, options = recorded(instruments,m,stage,None if condition=="native" else condition)
        if record["options"] != options:
            raise ValueError("unexpected affected contacts")
        a_cases = panel(w, "A", "test")
        cases = a_cases
        if obs is None:
            obs = original["observations"]["A/test"][0 if epoch == 0 else -1]
        else:
            cases += panel(w, "B", "test")
        # A and B share the novel names. Keep the domain when selecting the reference.
        outputs = answers(obs,cases)[:len(a_cases)]
        lookup = {q.index:(q,y) for q,y in zip(a_cases, outputs, strict=True)
                  if q.kind == "rule" and (q.left,q.right)==(left,right)}
        for path, idx in zip(record["questions"], sorted([index,index^1]), strict=True):
            q,y = lookup[idx]
            if path["case"] != asdict(q) or path["answer"] != y:
                raise ValueError("different raw response")
            for logits, symbol in zip([path["first"], path["second"]], y, strict=True):
                if (len(logits)!=len(ALPHABET) or not all(map(isfinite, logits))
                        or logits[ALPHABET.index(symbol)] != max(logits)):
                    raise ValueError("not a native greedy output")
            a = path["first"]
            correct = ALPHABET.index(q.answer[0])
            rival = max((i for i in range(len(a)) if i != correct), key=a.__getitem__)
            if path["rival"]!=ALPHABET[rival] or path["margin"]!=a[correct]-a[rival]:
                raise ValueError("inconsistent decision margin")
            for k, (t, drive) in enumerate(zip(path["trajectory"], [*q.prompt,None,None,y[0]],
                                                 strict=True),1):
                if (t["tick"]!=k or t["drive"]!=drive or len(t["activity"])!=78
                        or not all(map(isfinite,t["activity"])) or not isfinite(t["trace_l1"])
                        or t["trace_l1"]<0):
                    raise ValueError("invalid tick")
        x,y = record["questions"]
        for a,b,d in zip(x["trajectory"],y["trajectory"],record["separation"],strict=True):
            if d!=dist([a["activity"][i] for i in CORE],[b["activity"][i] for i in CORE]):
                raise ValueError("inconsistent internal distance")
        if any(record["separation"][:-5]):
            raise ValueError("inconsistent shared history")
    if expected:
        raise ValueError("missing trajectory")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path, help="compact path archive to create or check")
    parser.add_argument("--models", type=Path)
    parser.add_argument("--binary", type=Path)
    args = parser.parse_args()
    base = args.archive
    row = read([base/f"study-{SEED}.json.gz"], seeds=[SEED])[1][SEED]
    instruments = read_diagnostics([base/f"probes-{SEED}.json.gz"])[SEED]
    if args.models or args.binary:
        if not (args.models and args.binary):
            parser.error("both models and binary are needed for generation")
        run_data = trace(args.models, args.binary, row, instruments)
        verify(run_data, row, instruments)
        if args.output.exists():
            if dialog_roles.read(args.output)["traces"] != run_data["traces"]:
                raise ValueError("paths differ from previous run")
        else:
            dialog_roles.write(args.output, run_data)
    data = dialog_roles.read(args.output)
    verify(data,row,instruments)
    print("first lost", data["example"])
    print("world stage intervention first_answer second_answer first_margin second_margin"
          " distance_at_decision trace_L1_first trace_L1_second")
    for record in data["traces"]:
        a,b = record["questions"]
        print(record["world"], record["stage"], record["intervention"], a["answer"], b["answer"],
              *(round(v,5) for v in (a["margin"], b["margin"], record["separation"][-2],
                                      a["trajectory"][-2]["trace_l1"], b["trajectory"][-2]["trace_l1"])))


if __name__ == "__main__":
    main()
