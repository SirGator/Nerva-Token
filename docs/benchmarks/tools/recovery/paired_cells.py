"""Prespecified double dissociation using the same affected destinations in both arms."""
from dataclasses import asdict
from itertools import permutations
from math import isclose, isfinite

from dialog_word_steps import sha

from .behavior import both
from .confirmation import PLAN, SEEDS
from .doses import block
from .frozen import Request
from .score import answers, panel, questions
from .tasks import World

CONFIRM = SEEDS[8:]
KINDS = ("common", "core", "out", "all")
SOURCES = ("r", "f")
STAGES = ("A", "AB")


def choose(cells):
    """Maximal signed separation among distinct, equal-polarity cells. ID order breaks ties."""
    pairs = ((i,j) for i,j in permutations(sorted(cells),2) if cells[i]["sign"]==cells[j]["sign"])
    return min(pairs, key=lambda p:(-(cells[p[0]]["rank_value"] - cells[p[1]]["rank_value"]), *p))


def outgoing(graph, source):
    edges = {}
    for synapse, (a,b,_) in graph["edges"].items():
        if a==source:
            if b in edges or a==b or graph["cells"][str(b)][0] not in ("core","out"):
                raise ValueError("unsuitable source or non-simple graph")
            edges[b] = int(synapse)
    return edges


def masks(graph, r, f):
    """Select all common targets and partition them by destination population."""
    a, b = [graph["cells"][str(i)] for i in (r,f)]
    if r==f or a[1]!=b[1] or a[0]!="core" or b[0]!="core":
        raise ValueError("need different inner cells of identical polarity")
    left, right = outgoing(graph,r), outgoing(graph,f)
    shared = left.keys() & right.keys()
    result = {"native":[]}
    for key, edges in zip(SOURCES,(left,right),strict=True):
        result["all-"+key] = sorted(edges.values())
        result["common-"+key] = sorted(edges[t] for t in shared)
        for label in ("core","out"):
            result[label+"-"+key] = sorted(edges[t] for t in shared if graph["cells"][str(t)][0]==label)
        if sorted(result["core-"+key]+result["out-"+key]) != result["common-"+key]:
            raise ValueError("unaccounted shared targets")
    result["common-both"] = sorted(result["common-r"]+result["common-f"])
    result["release"] = []
    return result


def calibration_panel(w):
    return w.panel("A","valid",("fact",)) + w.panel("A","novel-valid",("rule",))


def requests(cases):
    return sha("".join(Request(q.prompt).wire() for q in cases))


def selection(probe, *, plan=PLAN):
    """Recalculate all 32 validation scores from raw responses without using test outcomes."""
    w = plan.world(probe["world"]["seed"],probe["world"]["mapping"])
    if asdict(w) != probe["world"] or probe["plan"]!=asdict(plan) or probe["split"]!="test":
        raise ValueError("unmatched study")
    cal = probe["calibration"]
    graph = probe["graph_a"]
    fields = {int(i):p for i,p in cal["info"].items()}
    ids = {int(i) for i,cell in graph["cells"].items() if cell[0]=="core"}
    if (set(fields)!=ids or len(ids)!=32 or len(cal["info"])!=len(ids)
            or set(cal["probes"])!=set(cal["info"])):
        raise ValueError("missing calibration cells")
    cases = calibration_panel(w)
    n = len(w.panel("A","valid",("fact",)))
    k = len(cases)-n
    expected = requests(cases)
    if cal["reference"]["opts"]:
        raise ValueError("calibration needs an intact reference")

    def counts(obs):
        if obs["engine"]!=probe["engine"] or obs["requests"]!=expected:
            raise ValueError("inconsistent validation drive")
        y = answers(obs,cases)
        flags = [value==q.answer for value,q in zip(y,cases,strict=True)]
        return sum(flags[:n]), sum(flags[n:])

    a, b = counts(cal["reference"])
    scores = {}
    for i, prop in fields.items():
        obs = cal["probes"][str(i)]
        x, y = counts(obs)
        # Compare integer numerators so exact ties always use the ID rule.
        score = (b-y)*n - (a-x)*k
        scores[i] = dict(sign=prop["sign"],rank_value=score)
        if (prop["sign"]!=graph["cells"][str(i)][1]
                or obs["sha256"]!=cal["reference"]["sha256"]
                or obs["opts"]!=block(sorted(outgoing(graph,i).values()))
                or not isclose((a-x)/n,prop["drop_fact"],rel_tol=0,abs_tol=1e-12)
                or not isclose((b-y)/k,prop["drop_rule"],rel_tol=0,abs_tol=1e-12)
                or not isclose(score/(n*k),prop["rank_value"],rel_tol=0,abs_tol=1e-12)):
            raise ValueError("inconsistent validation selection")
    r, f = choose(scores)
    selected = masks(graph, r, f)
    current = probe["graph_ab"]
    if (masks(current, r, f) != selected or len(graph["edges"])!=1557
            or len(set(map(int,graph["edges"])))!=len(graph["edges"])
            or any(not isfinite(e[2]) for g in (graph,current) for e in g["edges"].values())
            or {k:v[:2] for k,v in graph["cells"].items()} != {k:v[:2] for k,v in current["cells"].items()}
            or {k:v[:2] for k,v in graph["edges"].items()} != {k:v[:2] for k,v in current["edges"].items()}):
        raise ValueError("different edge identities or cell polarity after B")
    return dict(r=r,f=f), selected


def audit(probe, data, *, plan=PLAN):
    ids, groups = selection(probe, plan=plan)
    if (data["world"] != probe["world"] or data["plan"] != probe["plan"]
            or data["engine"] != probe["engine"] or data["split"]!="test"
            or data["ids"]!=ids or data["masks"]!=groups or set(data["checks"])!=set(ids)
            or set(data["observations"])!=set(STAGES)):
        raise ValueError("inconsistent paired intervention")
    for role, i in ids.items():
        expected = probe["calibration"]["probes"][str(i)]
        check = data["checks"][role]
        for field in ("engine","sha256","outputs","opts","questions","requests"):
            if check[field] != expected[field]:
                raise ValueError("failed to reproduce validation response")
    cases = both(plan.world(data["world"]["seed"],data["world"]["mapping"]), "test")
    digest = questions(cases)
    expected = requests(cases)
    for stage in STAGES:
        base = probe["results"][stage]["observations"][0]
        if (set(data["observations"][stage])!=set(groups) or base["opts"]
                or base["engine"]!=data["engine"] or base["requests"]!=expected
                or (stage=="A" and base["sha256"]!=probe["calibration"]["reference"]["sha256"])):
            raise ValueError("missing comparison or invalid baseline")
        for label, obs in data["observations"][stage].items():
            if (obs["opts"]!=block(groups[label]) or obs["engine"]!=data["engine"]
                    or obs["questions"]!=digest or obs["requests"]!=base["requests"]
                    or obs["sha256"]!=base["sha256"]
                    or (not groups[label] and obs["outputs"]!=base["outputs"])):
                raise ValueError("inconsistent blocking or sham response")
            answers(obs,cases)


def activity(data, signals):
    """Audit the stored columns and summarize both sources on identical A inputs at A and AB."""
    w = World(**data["world"])
    cases = panel(w, "A", "test")
    known = set(w.names("A"))
    labels = [("" if q.left in known else "new-")+q.kind for q in cases]
    source = data["signals"]
    if (signals["world"]!=data["world"] or signals["split"]!="test"
            or signals["signals_sha256"]!=source["sha256"]
            or source["questions"]!=questions(cases)
            or set(source["columns"])!=set(STAGES)):
        raise ValueError("different signal source")
    result = {}
    for stage, columns in source["columns"].items():
        before = signals["observations"][stage]["evaluation"]
        native = data["observations"][stage]["native"]
        if (set(columns)!=set(SOURCES) or before["sha256"]!=native["sha256"]
                or before["outputs"]!=native["outputs"][:2*len(cases)]
                or before["questions"]!=source["questions"]):
            raise ValueError("activity from another panel")
        result[stage] = {}
        for key, values in columns.items():
            if len(values)!=len(cases) or not all(map(isfinite, values)):
                raise ValueError("invalid signal values")
            result[stage][key] = {
                task:sum(abs(x) for x,t in zip(values, labels, strict=True) if task==t)/labels.count(task)
                for task in sorted(set(labels))}
    return result
