"""Join frozen interventions by start and question ID. No per-question oracle selection."""
from itertools import product

import dialog_roles
from .behavior import COMPLETE, both
from .contrasts import variants
from .metrics import recovery, transitions
from .score import answers, paired, panel
from .tasks import WORLDS, World


def read_diagnostics(paths):
    table, splits, engines = {}, set(), set()
    for path in paths:
        bundle = dialog_roles.read(path)
        if bundle["version"] != 1:
            raise ValueError("unexpected diagnostic format")
        keys = product(bundle["kinds"],bundle["seeds"],WORLDS)
        for (kind,seed,m),rec in zip(keys,bundle["records"],strict=True):
            pair = table.setdefault(seed,{}).setdefault(kind,{})
            if (m in pair or rec["world"]["mapping"] != m or rec["world"]["seed"] != seed
                    or rec["kind"] != kind or rec["split"] != bundle["split"]):
                raise ValueError("unmatched diagnostic")
            splits.add(rec["split"])
            engines.add(rec["engine"])
            pair[m] = rec
    if len(engines)!=1 or len(splits)!=1:
        raise ValueError("incompatible measurement sets")
    return table


def retrieval_scores(pair, source, condition):
    observed = {m: rec["observations"][source][condition] for m,rec in pair.items()}
    return both_scores(pair,observed)


def both_scores(pair, observed, *, world_type=World):
    parts = {}
    for m in WORLDS:
        record = pair[m]
        w,split=world_type(**record["world"]),record["split"]
        obs=observed[m]
        cases=both(w,split)
        out=answers(obs,cases)
        n=len(panel(w,"A",split))
        k=24*len(w.pairs("A",split))
        parts[m]=[("",cases[:k],out[:k]),("new-",cases[k:n],out[k:n]),
                  ("B-",cases[n:n+k],out[n:n+k]),("B-new-",cases[n+k:],out[n+k:])]
    return paired(parts)


def verify_retrieval(pair):
    for m in WORLDS:
        rec=pair[m]
        data=rec["observations"]
        for src, dst in (("A","AB"),("AB","A")):
            controls=data[src]
            for label in ("intact","sham","released", *(("no-learning",) if src=="A" else ())):
                if controls[label]["outputs"]!=controls["native"]["outputs"]:
                    raise ValueError(f"{label} changed the neutral output")
            if (controls[COMPLETE]["outputs"]!=data[dst]["native"]["outputs"]
                    or controls[COMPLETE]["donor"]!=data[dst]["native"]["sha256"]):
                raise ValueError("invalid donor replacement")
        for controls in data.values():
            if any(v["engine"]!=rec["engine"] or v["sha256"]!=controls["native"]["sha256"]
                   for v in controls.values()):
                raise ValueError("inconsistent frozen controls")


def returns(a,b,c):
    original=transitions(a,b)
    treated=recovery(a,b,c)
    return dict(kept=treated.retained, returned=treated.lost, kept_gain=treated.gained,
                first_hit=treated.missed, lost=original.lost, collateral=original.after-
                treated.retained-treated.gained, before=original.before, after=original.after,
                final=treated.total, total=original.total)


def linked(pair, source, label, novel=True, *, require_switch=True):
    """Indirect successes. Changing the link must change the answer in a pair of opposed cases."""
    result = {}
    for m in WORLDS:
        rec=pair[m]
        w,split=World(**rec["world"]),rec["split"]
        cases=variants(w,split)[label]
        obs=rec["observations"][source][label]
        raw=answers(obs,cases)
        seen = set(w.names("A"))
        for j,q in enumerate(cases):
            if (q.left not in seen)!=novel:
                continue
            other=cases[j^1]
            if (other.left,other.right,other.index)!=(q.left,q.right,q.index^1):
                raise ValueError("unmatched reference change")
            hit=raw[j]==q.answer
            if require_switch:
                if q.answer==other.answer:
                    continue
                hit=hit and raw[j^1]==other.answer
            result[m,q.left,q.right,q.index]=hit
    return result
