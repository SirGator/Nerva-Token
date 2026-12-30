"""Cross input pulses with removal of direct and output-mediated paths on cold ring graphs."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from assistant_run import digest
import dialog_roles
from hemisphere_audit import CORE, OUTPUT, verify
from recovery.doses import block
from recovery.frozen import Request

DELAY = 6
DRIVE = Request("A",wait=DELAY).wire()
PULSE = .4
EPSILON = 1e-6


def groups(h):
    if not h or len(CORE)%h:
        raise ValueError("unbalanced partition")
    size = len(CORE)//h
    return [list(CORE[i:i+size]) for i in range(0,len(CORE),size)]


def interventions(record):
    h,b = record["h"],record["b"]
    group = {i:j for j,ids in enumerate(groups(h)) for i in ids}
    feedback, bridges = [], []
    for k,(s,t,_) in enumerate(record["graph"]["edges"],1):
        if s in OUTPUT and t in CORE:
            feedback.append(k)
        if s in CORE and t in CORE and group[s]!=group[t]:
            bridges.append(k)
    if len(feedback)!=69 or len(bridges)!=len(CORE)*b:
        raise ValueError("wrong intervention size")
    result = {"intact":[],"without-feedback":feedback}
    if bridges:
        result.update({"without-bridges":bridges,"without-both":sorted(bridges+feedback)})
    return result


def trace(binary,model,removed,ids=(),value=PULSE):
    pulse = ["--pulse",",".join(f"{i}:{value}" for i in ids)] if ids else []
    return subprocess.check_output([binary,"recovery",model,"path",*block(removed),*pulse],
                                   input=DRIVE,text=True)


def measure(binary,folder,record):
    h,b = record["h"], record["b"]
    path = folder/f"h{h}-b{b}.nvt"
    subprocess.run([binary,"hemispheres",str(record["seed"]),str(h),str(b),"ring",path],
                   capture_output=True,check=True)
    if digest(path)!=record["model"]:
        raise ValueError("constructor returned a different graph")
    series = {}
    for kind,mask in interventions(record).items():
        no_pulse = trace(binary,path,mask)
        zero = trace(binary,path,mask,CORE,0.)
        if no_pulse!=zero:
            raise ValueError("zero pulse changed dynamics")
        active = [trace(binary,path,mask,ids) for ids in groups(h)]
        series[kind] = dict(removed=mask,base=no_pulse,zero=sha256(zero.encode()).hexdigest(),
                            active=active)
    release = trace(binary,path,[])
    if series["intact"]["base"]!=release or digest(path)!=record["model"]:
        raise ValueError("baseline changed after repeat")
    return dict(model=record["model"],h=h,b=b,series=series,
                release=sha256(release.encode()).hexdigest())


def parse(text):
    """Stop before feeding back the first chosen token. Keep the final tick in the raw archive."""
    *lines,last = text.splitlines()
    n,a,b = map(int,last.split())
    if n!=DELAY+2 or len(lines)!=n or not 0<=a<23 or not 0<=b<23:
        raise ValueError("different stimulus or response length")
    cells = []
    for i,line in enumerate(lines,1):
        code,tick,total,*values = line.split()
        if code!="tick" or int(tick)!=i or len(values)!=286 or not (0<=float(total)<np.inf):
            raise ValueError("bad activity measurement")
        cells.append(values)
    x = np.asarray(cells,dtype=np.float32).astype(np.float64)
    if not np.isfinite(x).all():
        raise ValueError("invalid cell activity")
    return x[:-1]


def propagation(record,kind,result):
    h = record["h"]
    mask = set(interventions(record)[kind])
    if result["removed"]!=sorted(mask) or result["zero"]!=sha256(result["base"].encode()).hexdigest():
        raise ValueError("incorrect mask or zero control")
    links = defaultdict(set)
    partition = groups(h)
    for k,(s,t,_) in enumerate(record["graph"]["edges"],1):
        if k not in mask:
            links[s].add(t)
    base = parse(result["base"])
    values = np.zeros((h,h,DELAY))
    paths = np.zeros((h,h,DELAY),dtype=bool)
    for source,(ids,text) in enumerate(zip(partition,result["active"],strict=True)):
        delta = abs(parse(text)-base)
        if np.any(delta[0]) or not np.any(delta[1,ids]):
            raise ValueError("missing or premature stimulus")
        reach = set(ids)
        for t in range(DELAY):
            if not set(np.flatnonzero(delta[t+1]))<=reach:
                raise ValueError("response before a possible input path")
            for target,indices in enumerate(partition):
                values[source,target,t] = delta[t+1,indices].max()
                paths[source,target,t] = bool(reach.intersection(indices))
            reach |= set().union(*(links[v] for v in reach))
    return values,paths


def describe(h,b,kind,values,paths):
    outside = ~np.eye(h,dtype=bool)
    y = values[outside]
    return dict(h=h,b=b,kind=kind,pairs=h*(h-1),possible=paths[outside].sum(axis=0).tolist(),
                changed=(y>0).sum(axis=0).tolist(),above=(y>EPSILON).sum(axis=0).tolist(),
                peak=y.max(axis=0,initial=0).tolist())


def rings(graphs):
    return [dict(seed=graphs["seed"],**r) for r in graphs["records"] if r["mode"]=="ring"]


def results(graphs,data):
    if (data["version"]!=1 or data["pulse"]!=PULSE or data["drive"]!=DRIVE
            or data["seed"]!=graphs["seed"]):
        raise ValueError("incorrect impulse study")
    for record,trial in zip(rings(graphs),data["trials"],strict=True):
        if (any(record[k]!=trial[k] for k in ("h","b","model"))
                or set(trial["series"])!=set(interventions(record))
                or trial["release"]!=trial["series"]["intact"]["zero"]):
            raise ValueError("mismatched graph or baseline")
        for kind,conditions in trial["series"].items():
            values,paths = propagation(record,kind,conditions)
            yield describe(record["h"],record["b"],kind,values,paths)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("graphs",type=Path)
    parser.add_argument("archive",type=Path)
    parser.add_argument("--binary",type=Path,help="construct and measure fresh copies")
    args = parser.parse_args()
    graphs = dialog_roles.read(args.graphs)
    verify(graphs)
    if args.binary:
        with TemporaryDirectory() as d:
            trials = [measure(args.binary,Path(d),item) for item in rings(graphs)]
        data = dict(version=1,engine=digest(args.binary),seed=graphs["seed"],drive=DRIVE,
                    pulse=PULSE,trials=trials)
        list(results(graphs,data))
        if not args.archive.is_file():
            dialog_roles.write(args.archive,data)
        elif dialog_roles.read(args.archive)["trials"]!=trials:
            raise ValueError("different measured path on replay")
    for row in results(graphs,dialog_roles.read(args.archive)):
        print(json.dumps(row,allow_nan=False))


if __name__=="__main__":
    main()
