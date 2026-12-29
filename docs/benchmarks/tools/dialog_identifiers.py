"""Can the graph preserve the order of two arbitrary identifier letters?"""
from collections import Counter
from dataclasses import replace
from itertools import combinations
import keyword
import re
from string import ascii_lowercase

import dialog_instructions as ins
import dialog_wording as task
import dialog_programs as p

VARIANTS=("twin","pair")
EXTRA=[x for x in ascii_lowercase if x not in p.NAMES]


def alphabet():
    pool=[]
    for a,b in combinations(ascii_lowercase,2):
        if any(s in ins.SHORT or keyword.iskeyword(s) for s in (a+b,b+a)):
            continue
        pool.append(a+b)
    return sorted(pool,key=lambda x:p.sha("nerva-double/"+x))


def panel():
    for k,s in enumerate(alphabet()[:32]):
        for j,op in enumerate(p.OPS):
            n=(5*k+2*j)%9+1
            for i,x in enumerate((s,s[::-1])):
                prompt=p.render(x,n,j,(k+j)%3,p.ORDERS[0])
                yield p.Program(f"letters-{k}-{j}-{i}",prompt,"letters",x,op,n)


def names(variant):
    if variant not in VARIANTS:
        raise ValueError("unexpected identifier variant")
    pool=alphabet()[32:]
    # Two distinct characters versus doubled letters, equal marginal counts.
    for i in range(1344):
        a,b=pool[(73*i)%len(pool)]
        yield a+a if variant=="twin" else a+b
        yield b+b if variant=="twin" else b+a


def samples(variant):
    pairs=iter(names(variant))
    slots=sorted(range(8064),key=lambda i:p.sha("nerva-slot/"+str(i)))
    replacements={i:x for i,x in zip(slots[:2688],pairs,strict=True)}
    replacements.update((i,EXTRA[k%len(EXTRA)]) for k,i in enumerate(slots[2688:3360]))
    for i,r in enumerate(task.samples("crossed")):
        if i not in replacements:
            yield r
            continue
        x=replacements[i]
        prompt,count=re.subn(r"\b"+r.name+r"\b",x,r.prompt)
        if count!=1 or not x.isidentifier() or keyword.iskeyword(x):
            raise ValueError(f"ambiguous substitution at {r.key}")
        yield replace(r,prompt=prompt,name=x)


def corpus(variant):
    examples=list(samples(variant))
    targets=[*p.panel(),*task.fresh(),*panel()]
    ins.check_training(examples)
    if (len(examples)!=8064 or
            not {r.prompt for r in examples}.isdisjoint(r.prompt for r in [*targets,*p.CASES]) or
            not {r.answer for r in examples}.isdisjoint(r.answer for r in targets) or
            not {r.name for r in examples}.isdisjoint(r.name for r in panel())):
        raise ValueError("unexpected exposure or changed data size")
    return "".join(f"{r.prompt}\t{r.answer}\n" for r in examples)


def audit():
    a,b=map(corpus,VARIANTS)
    if Counter(a)!=Counter(b):
        raise ValueError("character frequencies differ")
    for v in VARIANTS:
        text=corpus(v)
        rows=list(samples(v))
        print(v,p.sha(text),len(text.encode()),len(set(r.prompt for r in rows)),
              len(set(r.name for r in rows)),len(set(r.answer for r in rows)))
    print("panel",p.fingerprint(panel()))


if __name__=="__main__":
    audit()
