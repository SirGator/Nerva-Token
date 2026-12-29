"""Blind the choice of cell targets to all test answers. Reuse masks at CA and CAB."""
from statistics import mean, pstdev

from .behavior import both, certify, state
from .frozen import graph, run
from .score import answers
from .tasks import World, permute

CONTACTS = (0, 16, 32, 78, 156)
PULSES = (0, 0.025, 0.1, 0.4, 1.6)
GATE = (0, 0.03125, 0.125, 0.5)
UNITS = (0, 1, 2, 4)
DRAWS = range(3)


def block(edges):
    return ["--block", ",".join(map(str, edges))] if edges else []


def contact_ids(g, cells):
    return sorted(i for i, (src, _, _) in g["edges"].items() if src in cells)


def core(g):
    return sorted(i for i,v in g["cells"].items() if v[0]=="core")


def characteristics(g, activity):
    result = {}
    for i, cell in enumerate(g["cells"]):
        layer, sign, bias, memory = g["cells"][cell]
        if layer != "core":
            continue
        coords = list(g["edges"].values())
        degree_in = sum(b == cell for _,b,_ in coords)
        weights = [x for a,_,x in coords if a == cell]
        result[cell] = dict(sign=sign, bias=bias, memory=memory, incoming=degree_in,
                            outgoing=len(weights), magnitude=mean(weights) if weights else 0,
                            activity=float(abs(activity[:,i]).mean()))
    return result


def compare_units(info, targets, seed, draw):
    """Sample from the three nearest remaining controls, preferring equal polarity."""
    keys = ("incoming","outgoing","magnitude","activity")
    scale = {k:pstdev(p[k] for p in info.values()) or 1 for k in keys}
    pool = sorted(set(info) - set(targets))
    out = []
    for i, target in enumerate(targets):
        def distance(c):
            return sum(((info[c][k]-info[target][k])/scale[k])**2 for k in keys)
        eligible = [c for c in pool if info[c]["sign"]==info[target]["sign"]] or pool
        nearest = sorted(eligible,key=lambda c:(distance(c),c))[:3]
        chosen = permute(nearest,seed,f"graded/{draw}/{i}")[0]
        pool.remove(chosen)
        out.append(chosen)
    return out


def calibration(binary,ca,w,g):
    # Direct questions only, scored as individual answers in this world.
    a = w.panel("A","valid",("fact",))
    b = w.panel("A","novel-valid",("rule",))
    panel = a+b
    def score(obs):
        y = answers(obs,panel)
        return (mean(u==q.answer for u,q in zip(y[:len(a)],a,strict=True)),
                mean(u==q.answer for u,q in zip(y[len(a):],b,strict=True)))
    reference, (_,_,activity) = run(binary,ca,panel,states=True)
    f,r = score(reference)
    info = characteristics(g,activity)
    probes = {}
    for cell in core(g):
        ids = contact_ids(g,[cell])
        probes[cell] = run(binary,ca,panel,opts=block(ids))
        f1,r1 = score(probes[cell])
        info[cell].update(drop_fact=f-f1, drop_rule=r-r1, rank_value=(r-r1)-(f-f1))
    top = sorted(info,key=lambda c:(-info[c]["rank_value"],c))[:4]
    # Match the largest requested set once, then use its nested prefixes.
    matched = [compare_units(info,top,w.seed,d) for d in DRAWS]
    return dict(reference=reference,probes=probes,info=info,top=top,matched=matched)


def interventions(g,calibration,seed):
    """Each larger dose uses the same component identities as the preceding dose."""
    yield "baseline",0,0,[]
    for draw in DRAWS:
        order=permute(sorted(g["edges"]),seed,f"mask/{draw}")
        for size in CONTACTS[1:]:
            yield "edges",draw,size,block(order[:size])
        selected=permute(core(g),seed,f"pulse/{draw}")[:8]
        signs=permute([1,-1]*4,seed,f"sign/{draw}")
        for dose in PULSES:  # explicit zero currents also traverse the probe code
            currents = ",".join(f"{i}:{s*dose}" for i,s in zip(selected,signs,strict=True))
            yield "pulse",draw,dose,["--pulse",currents]
        for k in UNITS[1:]:
            ids=contact_ids(g,calibration["matched"][draw][:k])
            yield "matched",draw,k,block(ids)
    for k in UNITS[1:]:
        yield "targeted",0,k,block(contact_ids(g,calibration["top"][:k]))
    for label,sign in (("bias-up",1),("bias-down",-1)):
        for size in GATE:
            yield label,0,size,["--gate-delta",str(sign*size)]


def robustness(folder,binary,split):
    ca, origin = state(folder,"A")
    cab, later = state(folder,"AB")
    w = World(**origin["world"])
    g,h = graph(binary,ca),graph(binary,cab)
    if ({i:v[:2] for i,v in g["edges"].items()} != {i:v[:2] for i,v in h["edges"].items()}
            or {i:v[:2] for i,v in g["cells"].items()} != {i:v[:2] for i,v in h["cells"].items()}
            or later["exports"][0]!=origin["final"]):
        raise ValueError("unmatched structures")
    controls=calibration(binary,ca,w,g)
    protocol=list(interventions(g,controls,w.seed))
    data={}
    for name,file in (("A",ca),("AB",cab)):
        cases=both(w,split)
        rows=[]
        for kind,draw,size,opts in protocol:
            obs=run(binary,file,cases,opts=opts)
            if not rows:
                certify(folder,name,file,obs,w,split,origin["plan_spec"]["epochs"],"A")
                if name=="AB":
                    certify(folder,name,file,obs,w,split,origin["plan_spec"]["epochs"],"B")
            if size==0 and rows and rows[0]["outputs"]!=obs["outputs"]:
                raise ValueError("nonzero effect of a sham intervention")
            rows.append(dict(kind=kind,draw=draw,dose=size,**obs))
        release=run(binary,file,cases)
        if release["outputs"]!=rows[0]["outputs"]:
            raise ValueError("irreversible diagnostic")
        data[name]=dict(observations=rows,release=release)
        print("robustness",w.seed,w.mapping,name,flush=True)
    return dict(world=origin["world"],plan=origin["plan_spec"],split=split,
                graph_a=g,graph_ab=h,calibration=controls,results=data)
