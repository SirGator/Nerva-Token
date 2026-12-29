"""Calibrate a separate linear readout on practiced pairs. It never feeds the model."""
from hashlib import sha256
from io import BytesIO

import numpy as np

from .behavior import certify, state
from .doses import core
from .frozen import graph, run
from .score import panel
from .tasks import ALPHABET, KINDS, World, permute

SHUFFLES = 16


def margins(scores, target):
    """Signed score difference from the strongest incorrect port. Ties give zero."""
    y = np.asarray(target)
    if scores.ndim!=2 or len(scores)!=len(y) or (y < 0).any() or (y >= scores.shape[1]).any():
        raise ValueError("unmatched port targets")
    row = np.arange(len(y))
    other = scores.copy()
    other[row,y] = -np.inf
    return scores[row,y] - other.max(axis=1)


def ridge(x, y):
    """Unit L2 penalty on the 32 slopes, no penalty on the intercept."""
    if len(x)!=len(y) or not len(x) or x.ndim!=2 or y.ndim!=2:
        raise ValueError("expected two aligned nonempty matrices")
    a,b = x.mean(axis=0), y.mean(axis=0)
    z = x-a
    coef = np.linalg.solve(z.T@z + np.eye(x.shape[1]), z.T@(y-b))
    return coef, b-a@coef


def calibration(w, practice, x):
    result={}
    for task in KINDS:
        rows=[j for j,q in enumerate(practice) if q.kind==task]
        values=[1.0 if practice[i].answer[0]=="1" else -1.0 for i in rows]
        labels=np.asarray([values]+[permute(values,w.seed,f"labels/{task}/{i}")
                                   for i in range(SHUFFLES)]).T
        result[task]=ridge(x[rows],labels)
    return result


def decode(cases, coefficients, x):
    result=np.empty((len(cases),SHUFFLES+1),dtype=np.float64)
    for task in KINDS:
        rows=[j for j,q in enumerate(cases) if q.kind==task]
        w,b=coefficients[task]
        result[rows]=x[rows]@w+b
    if not np.isfinite(result).all() or any(q.kind not in KINDS for q in cases):
        raise ValueError("invalid probe data")
    return ["".join("1" if v>=0 else "2" for v in column) for column in result.T]


def physiology(folder,binary,split):
    ca, origin=state(folder,"A")
    cab,_=state(folder,"AB")
    c0,_=state(folder,"A",0)
    w=World(**origin["world"])
    g=graph(binary,ca)
    rows=[list(g["cells"]).index(k) for k in core(g)]
    practiced=w.panel("A","train")[:32*24]
    evaluated=panel(w,"A",split)
    models={"C0":c0,"A":ca,"AB":cab}
    raw, probes, signals = {}, {}, {}
    for key,file in models.items():
        obs={}
        for subset,cases in (("train",practiced),("evaluation",evaluated)):
            result,(first,second,all_cells)=run(binary,file,cases,states=True)
            signals[key+"_"+subset]=all_cells[:,rows].astype(np.float64)
            if subset=="evaluation":
                certify(folder,"A" if key=="C0" else key,file,result,w,split,
                        0 if key=="C0" else origin["plan_spec"]["epochs"],"A")
                y=[ALPHABET.index(q.answer[0]) for q in cases]
                stop=[ALPHABET.index(".")]*len(cases)
                result["margin"]=margins(first,y).astype(float).tolist()
                result["stop_margin"]=margins(second,stop).astype(float).tolist()
                result["correct_digit_preference"] = "".join(
                    "1" if a>=b else "2" for a,b in
                    first[:,[ALPHABET.index("1"),ALPHABET.index("2")]])
                signals[key+"_first"]=first
                signals[key+"_second"]=second
            obs[subset]=result
        raw[key]=obs
        probes[key]=calibration(w,practiced,signals[key+"_train"])
    predictions={}
    for train,test in (("C0","C0"),("A","A"),("A","AB"),("AB","AB")):
        predictions[train+"-"+test]=decode(evaluated,probes[train],signals[test+"_evaluation"])
    # The compact result includes predictions for every label permutation.
    # The larger, reproducible local file has the full-precision signal rows.
    blob=BytesIO()
    np.savez_compressed(blob,**signals)
    data=blob.getvalue()
    path=folder / f"cells-{split}.npz"
    if not path.exists():
        with path.open("xb") as f:
            f.write(data)
    if path.read_bytes()!=data:
        raise ValueError("unexpected local signal archive")
    return dict(observations=raw,world=origin["world"],plan=origin["plan_spec"],split=split,
                predictions=predictions,rows=rows,signals_sha256=sha256(data).hexdigest(),
                signals_bytes=len(data))
