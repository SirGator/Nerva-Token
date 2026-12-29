"""Control the association between an input byte and the intended Python operation."""
from collections import Counter
from dataclasses import replace

import dialog_instructions as ins
import dialog_programs as p
import dialog_wording as task


VARIANTS=("tied","uniform","balanced")


def count_m(variant,op):
    if op not in p.OPS:
        raise ValueError("unexpected operation")
    if variant=="tied":
        return 784 if op=="*" else 0
    if variant=="uniform":
        return 98
    if variant=="balanced":
        return 0 if op=="*" else 112
    raise ValueError("unexpected assignment")


def samples(variant):
    rows=list(task.samples("crossed"))
    labels={}
    for op in p.OPS:
        pool=sorted((i for i,r in enumerate(rows) if r.op==op),
                    key=lambda i:p.sha("nerva-label/"+rows[i].key))
        if len(pool)!=1008:
            raise ValueError("unexpected task frequencies")
        for j,i in enumerate(pool[:784]):
            labels[i]=("M" if j<count_m(variant,op) else "Q",j%2)
    for i,r in enumerate(rows):
        if i not in labels:
            yield r
            continue
        letter,after=labels[i]
        mark=f"[{letter}]"
        q=f"{r.prompt} {mark}" if after else f"{mark} {r.prompt}"
        yield replace(r,prompt=q)


def corpus(variant):
    data=list(samples(variant))
    ins.check_training(data)
    other=[*p.panel(),*task.fresh(),*p.CASES]
    if (not {r.prompt for r in data}.isdisjoint(r.prompt for r in other) or
            not {r.answer for r in data}.isdisjoint(r.answer for r in [*p.panel(),*task.fresh()])):
        raise ValueError("training and questions overlap")
    return "".join(f"{r.prompt}\t{r.answer}\n" for r in data)


def audit():
    reference=None
    for v in VARIANTS:
        data=corpus(v)
        layout=list(data.replace("[M]","[Q]").splitlines())
        if reference is None:
            reference=layout,Counter(data)
        if (layout,Counter(data))!=reference or (data.count("[M]"),data.count("[Q]"))!=(784,5488):
            raise ValueError("labelled prompt inventory mismatch")
        print(v,p.sha(data),len(data.encode()),len(set(layout)))


if __name__=="__main__":
    audit()
