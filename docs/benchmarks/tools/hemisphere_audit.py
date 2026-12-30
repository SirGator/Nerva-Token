"""Audit exported NERVA graphs independently of the constructor. No training or task targets."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from math import isfinite
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from assistant_run import digest
import dialog_roles
from recovery.frozen import Request
from recovery.tasks import ALPHABET

GROUPS = (1,2,3,4,6,8,16)
DOSES = (0,1,3,6)
MODES = ("ring","swap1","swap2")
CONDITIONS = tuple((h,b,m) for h in GROUPS for b in (DOSES if h!=1 else (0,)) for m in MODES)
INPUT, OUTPUT, CORE = range(23), range(23,46), range(46,286)
DRIVES = tuple(ALPHABET)+("ABCDEF12", "BADCFE21", ALPHABET, ALPHABET[::-1])


def parse_graph(text):
    """Retain the complete ordinary graph dump in implicit ascending ID order."""
    cells, edges, gate = [], [], None
    for line in text.splitlines():
        match line.split():
            case ["gate",a,b,c] if gate is None:
                gate = [float(a),float(b),float(c)]
            case ["cell",i,kind,sign,bias,memory] if int(i)==len(cells):
                cells.append([kind,int(sign),float(bias),float(memory)])
            case ["edge",i,s,t,w] if int(i)==len(edges)+1:
                edges.append([int(s),int(t),float(w)])
            case _:
                raise ValueError("unexpected, repeated or missing graph descriptor")
    return dict(cells=cells,edges=edges,gate=gate)


def reachable(seeds, links):
    seen = set(seeds)
    queue = list(seen)
    while queue:
        for t in links.get(queue.pop(),()):
            if t not in seen:
                queue.append(t)
                seen.add(t)
    return seen


def validate_ring(incoming, size, b):
    """Recover the latent order from slot zero. No PRNG, cell ordering or seed needed."""
    successor = {t:incoming[t][0] for t in CORE}
    for t in CORE:
        visited = set()
        x = t
        for _ in range(size):
            visited.add(x)
            x = successor[x]
        if len(visited)!=size or x!=t:
            raise ValueError("disconnected inner cycle")
        for source in incoming[t][:12-b]:
            x = successor[x]
            if source!=x:
                raise ValueError("wrong ring shift")
    if b:
        peer = {t:incoming[t][-1] for t in CORE}
        for t in CORE:
            x = t
            for _ in range(len(CORE)//size):
                x = peer[x]
            if x!=t or peer[successor[t]]!=successor[peer[t]]:
                raise ValueError("shifted bridge alignment")
            x = peer[t]
            for source in reversed(incoming[t][12-b:]):
                if source!=x:
                    raise ValueError("wrong bridge offset")
                x = successor[x]


def audit(graph,h,b,mode):
    if (h,b,mode) not in CONDITIONS:
        raise ValueError("unregistered architecture")
    cells = graph["cells"]
    edges = graph["edges"]
    if (len(cells)!=286 or len(edges)!=4053 or graph["gate"]!=[-4.,8.,-.5]
            or len({(s,t) for s,t,_ in edges})!=4053):
        raise ValueError("unexpected total or duplicate edges")
    size = len(CORE)//h
    def group(i):
        return (i-CORE.start)//size
    for i,cell in enumerate(cells):
        kind = "in" if i in INPUT else "out" if i in OUTPUT else "core"
        if cell!=[kind,(-1 if i in CORE and (i-45)%5==0 else 1),0.,.3]:
            raise ValueError("different port order, polarity or initial cell")
    if Counter(group(i) for i in CORE if cells[i][1]<0)!={g:48//h for g in range(h)}:
        raise ValueError("unbalanced inhibitory cells")
    forward, reverse, inner = (defaultdict(set) for _ in range(3))
    incoming = defaultdict(list)
    ports,feedback,output,excit = Counter(), Counter(), Counter(), Counter()
    degrees = Counter()
    counts = Counter()
    for s,t,w in edges:
        if s==t or not isfinite(w) or not 0<w<=1:
            raise ValueError("invalid contact")
        forward[s].add(t)
        reverse[t].add(s)
        if s in INPUT and t in CORE:
            ports[s]+=1
        elif s in OUTPUT and t in CORE:
            feedback[s]+=1
        elif s in CORE and t in OUTPUT:
            output[t]+=1
            if cells[s][1]>0:
                excit[t]+=1
        elif s in CORE and t in CORE:
            incoming[t].append(s)
            external = group(s)!=group(t)
            if external and (group(s)+1)%h!=group(t):
                raise ValueError("wrong group direction")
            if not external:
                inner[s].add(t)
            degrees[s,"out",external]+=1
            degrees[t,"in",external]+=1
            counts[group(s),group(t)]+=1
        else:
            raise ValueError("illegal projection")
    if (ports!={i:24 for i in INPUT} or feedback!={i:3 for i in OUTPUT}
            or sum(output.values())!=552 or set(excit)!=set(OUTPUT)):
        raise ValueError("missing ports or incorrect peripheral budgets")
    for i in CORE:
        for kind in ("in","out"):
            if degrees[i,kind,True]!=b or degrees[i,kind,False]!=12-b:
                raise ValueError("different local or bridge degree")
    for g in range(h):
        local = {i for i in CORE if group(i)==g}
        if (reachable([min(local)],inner)!=local
                or not any(t in local for s in INPUT for t in forward[s])
                or not any(s in local for t in OUTPUT for s in reverse[t])):
            raise ValueError("missing direct group access or unreachable cells")
        # A regular finite directed subgraph that reaches the whole group from
        # one vertex is strongly connected. Check the reverse path as well.
        backward = {t:set(incoming[t])&local for t in local}
        if reachable([min(local)],backward)!=local:
            raise ValueError("missing inner return path")
    if (not set(CORE)<=reachable(INPUT,forward)
            or not set(CORE)<=reachable(OUTPUT,reverse)):
        raise ValueError("unreachable interior")
    if mode=="ring":
        validate_ring(incoming,size,b)
    # A two-edge path exists through an output even when no recurrent
    # edge directly crosses a boundary. Count ordered group pairs only once.
    bypass = Counter((group(s),group(t)) for port in OUTPUT
                     for s in reverse[port] for t in forward[port] if group(s)!=group(t))
    return dict(bridges=sum(count for (i,j),count in counts.items() if i!=j),
                direct=sum(i!=j for i,j in counts),
                feedback_pairs=len(bypass), feedback_paths=sum(bypass.values()),
                via_output=[list(x)+[v] for x,v in sorted(bypass.items())],
                per_output=[output[i] for i in OUTPUT],
                signs=[sum(cells[s][1]<0 for s in incoming[t]) for t in CORE])


def states(reader, path):
    raw = "".join(Request(x).wire() for x in DRIVES)
    out = subprocess.check_output([reader,"recovery",path,"states"],input=raw.encode())
    answers = []
    for line,prompt in zip(out.decode().splitlines(),DRIVES,strict=True):
        n,a,b,*features = line.split()
        values = list(map(float,features))
        if (int(n)!=len(prompt)+3 or len(values)!=332 or not all(map(isfinite,values))):
            raise ValueError("unexpected state width or duration")
        for i,k in enumerate((int(a),int(b))):
            scores = values[i*23:i*23+23]
            if not 0<=k<23 or scores[k]!=max(scores):
                raise ValueError("inconsistent free output")
            answers.append(ALPHABET[k])
    return dict(answers="".join(answers),states=sha256(out).hexdigest())


def make(exporter,reader,folder,seed,h,b,mode):
    path = folder/f"{seed}-{h}-{b}-{mode}.nvt"
    args = [exporter,"hemispheres",str(seed),str(h),str(b),mode]
    check = path.with_suffix(".second")
    result = subprocess.check_output([*args,path],text=True)
    again = subprocess.check_output([*args,check],text=True)
    if result!=again or path.read_bytes()!=check.read_bytes():
        raise ValueError("non-repeating graph")
    accepted,rejected = map(int,result.split())
    text = subprocess.check_output([reader,"recovery",path,"graph"],text=True)
    return dict(h=h,b=b,mode=mode,accepted=accepted,rejected=rejected,model=digest(path),
                graph=parse_graph(text),**states(reader,path))


def fixed_slots(base,graph,*,signs=False):
    if graph["cells"]!=base["cells"] or graph["gate"]!=base["gate"]:
        raise ValueError("changed cells")
    for a,c in zip(base["edges"],graph["edges"],strict=True):
        if a[0] in CORE and a[1] in CORE:
            if (a[1:]!=c[1:] or c[0] not in CORE
                    or (signs and base["cells"][a[0]][1]!=graph["cells"][c[0]][1])):
                raise ValueError("invalid recurrent change")
        elif a!=c:
            raise ValueError("peripheral contact changed")


def overlap(left,right):
    a,b = ({(s,t) for s,t,_ in g["edges"] if s in CORE and t in CORE} for g in (left,right))
    return len(a&b)


def verify(data):
    if (data["version"]!=1 or data["alphabet"]!=ALPHABET or data["drives"]!=list(DRIVES)
            or len(data["labels"])!=len(GROUPS)):
        raise ValueError("wrong stimulus or comparison")
    records = data["records"]
    base = records[0]
    for h,label in zip(GROUPS,data["labels"],strict=True):
        if label!=dict(h=h,**{k:base[k] for k in ("answers","states","model")}):
            raise ValueError("label changed the reference")
    summary = []
    rings = {}
    seen = set()
    for (h,b,mode),r in zip(CONDITIONS,records,strict=True):
        attempts = 0 if mode=="ring" else 28800
        if ((h,b,mode)!=(r["h"],r["b"],r["mode"]) or r["model"] in seen
                or min(r["accepted"],r["rejected"])<0 or r["accepted"]+r["rejected"]!=attempts
                or len(r["answers"])!=2*len(DRIVES) or not set(r["answers"])<=set(ALPHABET)):
            raise ValueError("inconsistent matrix or switch count")
        seen.add(r["model"])
        graph = r["graph"]
        info = audit(graph,h,b,mode)
        fixed_slots(base["graph"],graph)
        if mode=="ring":
            rings[h,b] = graph
            if b and overlap(rings[h,0],graph)!=240*(12-b):
                raise ValueError("different internal reference endpoints")
        else:
            fixed_slots(rings[h,b],graph,signs=True)
        summary.append(dict(h=h,b=b,mode=mode,accepted=r["accepted"],rejected=r["rejected"],
                            overlap=overlap(rings[h,b],graph),**info))
    return summary


def collect(exporter,reader,seed):
    with TemporaryDirectory() as d:
        folder = Path(d)
        records = [make(exporter,reader,folder,seed,*spec) for spec in CONDITIONS]
        labels = []
        for h in GROUPS:
            item = make(exporter,reader,folder,seed,h,0,"labels")
            if item["graph"]!=records[0]["graph"]:
                raise ValueError("incorrect label-only graph")
            labels.append(dict(h=h,**{k:item[k] for k in ("answers","states","model")}))
    return dict(version=1,seed=seed,alphabet=ALPHABET,drives=list(DRIVES),
                exporter=digest(exporter),reader=digest(reader),records=records,labels=labels)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("--exporter",type=Path)
    parser.add_argument("--reader",type=Path)
    parser.add_argument("--seed",type=int,default=19080)
    args = parser.parse_args()
    if args.exporter:
        data = collect(args.exporter,args.reader or args.exporter,args.seed)
        verify(data)
        if not args.archive.exists():
            dialog_roles.write(args.archive,data)
        previous = dialog_roles.read(args.archive)
        if any(previous[k]!=data[k] for k in ("version","seed","alphabet","drives","records","labels")):
            raise ValueError("graphs or paths changed in new build")
    elif args.reader:
        parser.error("--reader requires --exporter")
    data = dialog_roles.read(args.archive)
    if data["seed"]!=args.seed:
        parser.error("check archive seed")
    print("H per_target mode bridges direct_pairs feedback_pairs two_step_paths accepted rejected shared")
    for row in verify(data):
        print(*(row[k] for k in ("h","b","mode","bridges","direct","feedback_pairs","feedback_paths",
                                "accepted","rejected","overlap")))


if __name__=="__main__":
    main()
