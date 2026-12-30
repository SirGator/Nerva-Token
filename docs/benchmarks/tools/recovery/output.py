"""An uncalibrated three-factor contrast on actual pre-decision digit logits."""
from functools import lru_cache
from math import fsum, isfinite

from .spelling import questions, relation
from .tasks import WORLDS

PROTOCOL = "7ebd5c2f057e6d7df9a0ef130cb4947011e74bf3"
BASE = ("C0","A","AB","onlyB","priorB","refresh","refreshBlock","AB-early-unseen")
STRATA = ("within","regular","first","last","other","none")
METRICS = ("contrast","consistent","over01","over05","preferred","first","complete")
INDICES = (2,3,4,5)
SIGNS = (1,-1,-1,1)
PANELS = ("within","regular")


def stages(variables):
    return BASE + (("AB16",) if variables else ("AB-A","delayed"))


def include(q):
    return q.kind == "rule" and q.index in INDICES


@lru_cache(maxsize=128)
def prompts(w):
    result = tuple(q for key in PANELS for q in questions(w,key) if include(q))
    if (len(result) != 4*(56+128) or len(set(q.prompt for q in result)) != len(result)
            or len(set(q.key for q in result)) != len(result)):
        raise ValueError("unbalanced output questions")
    return result


def compare(digits, answers):
    """Neither worlds nor questions are reweighted. The two targets remain free outputs."""
    diff, signed, first, complete = {}, [], True, True
    if set(digits) != set(WORLDS) or answers.keys() != digits.keys():
        raise ValueError("incomplete pair of worlds")
    for m in WORLDS:
        diff[m] = []
        for (one,two),y,sign in zip(digits[m],answers[m],SIGNS,strict=True):
            z = one-two
            if (not all(map(isfinite,(one,two,z))) or len(y)!=2 or (y[0]=="1" and z<0)
                    or (y[0]=="2" and z>0)):
                raise ValueError("invalid output logits")
            diff[m].append(z)
            target = m[0 if sign==1 else 1]
            signed.append(sign*z*(1 if m=="12" else -1))
            first &= y[0]==target
            complete &= y==target+"."
    deltas = [x-y for x,y in zip(diff["12"],diff["21"],strict=True)]
    margins = [s*d for s,d in zip(SIGNS,deltas,strict=True)]
    weak = min(margins)
    contrast = fsum(margins)/8
    if not isfinite(contrast):
        raise ValueError("nonfinite paired contrast")
    return dict(contrast=contrast, consistent=weak>0, over01=weak>.1, over05=weak>.5,
                preferred=min(signed)>0, first=first, complete=complete, differences=deltas)


def aligned(worlds, observations, raw):
    """One row per opposed display, each scored at both reference choices in both worlds."""
    cases = {m:prompts(worlds[m]) for m in WORLDS}
    if any(len(observations[m]["digit_logits"]) != len(cases[m])
           or len(raw[m]) != len(cases[m]) for m in WORLDS):
        raise ValueError("unaligned scores")
    result = {}
    for j in range(0,len(cases["12"]),4):
        queries = {m:qs[j:j+4] for m,qs in cases.items()}
        q = queries["12"][0]
        if (any(x.index!=index or (x.left,x.right)!=(q.left,q.right)
                or x.answer != m[0 if sign==1 else 1]+"."
                for m,part in queries.items() for x,index,sign in zip(part,INDICES,SIGNS,strict=True))
                or [x.prompt for x in queries["12"]] != [x.prompt for x in queries["21"]]):
            raise ValueError("changed request or assignment")
        key = ("within" if j < 56*4 else "regular", q.left,q.right)
        if key in result:
            raise ValueError("duplicate reference pair")
        result[key] = compare({m:obs["digit_logits"][j:j+4] for m,obs in observations.items()},
                              {m:raw[m][j:j+4] for m in WORLDS})
    return result


def summarize(arms):
    """Define loss once, at the unmodified A and AB endpoints on these exact eight cases."""
    keys = arms["A"].keys()
    if any(row.keys()!=keys for row in arms.values()):
        raise ValueError("unmatched risk sets")
    lost = {k for k in keys if arms["A"][k]["complete"] and not arms["AB"][k]["complete"]}
    out = {}
    for part in STRATA:
        selected = [k for k in keys if k[0]==part or (k[0]=="regular" and relation(*k[1:])==part)]
        for label,ids in (("all",selected),("lost",[k for k in selected if k in lost])):
            sample = dict(n=len(ids), stages={})
            for name,rows in arms.items():
                sample["stages"][name] = {field:(fsum(rows[k][field] for k in ids)/len(ids) if ids else None)
                                           for field in METRICS}
            out.setdefault(part,{})[label] = sample
    return out
