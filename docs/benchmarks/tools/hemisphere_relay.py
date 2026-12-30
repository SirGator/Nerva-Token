"""An exploratory, post hoc intervention at the silent two-contact path in seed 19080."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from assistant_run import digest
import dialog_roles
from hemisphere_audit import verify
from hemisphere_paths import DRIVE, PULSE, groups, parse, propagation, rings
from recovery.doses import block

DOSES = (0.,.001,.005,.01,.025,.05,.1)
SOURCE, RELAY, TARGET = 65,23,129
FIRST, SECOND = 4025,555
INPUTS = groups(16)[1]
TARGETS = groups(16)[5]


def settings():
    for amount in DOSES:
        yield RELAY,amount,[]
    for removed in ([FIRST],[SECOND],[553]):
        yield RELAY,.05,removed
    yield 24,.05,[]


def locate(graphs,paths):
    """Check that the case really was the unique reachable but silent pair at lag two."""
    entry, = [r for r in rings(graphs) if (r["h"],r["b"])==(16,0)]
    trial, = [r for r in paths["trials"] if (r["h"],r["b"])==(16,0)]
    if paths["seed"]!=19080 or graphs["seed"]!=19080 or entry["model"]!=trial["model"]:
        raise ValueError("the example belongs to a specific graph")
    baseline = trial["series"]["intact"]
    values,possible = propagation(entry,"intact",baseline)
    missed = np.argwhere((values[:,:,2]==0)&possible[:,:,2])
    if missed.tolist()!=[[1,5]]:
        raise ValueError("missing the original discrepancy")
    edges = entry["graph"]["edges"]
    routes = [(i,j,s,k,t) for i,(s,k,_) in enumerate(edges,1) if s in INPUTS
              for j,(m,t,_) in enumerate(edges,1) if m==k and t in TARGETS]
    if (routes!=[(FIRST,SECOND,SOURCE,RELAY,TARGET)] or edges[552][:2]!=[23,265]
            or entry["graph"]["cells"][SOURCE][1]!=-1):
        raise ValueError("different contacts")
    return entry,baseline


def record(binary,model,port,amount,removed,active):
    drives = [f"{port}:{amount}"] if amount else []
    if active:
        drives.extend(f"{i}:{PULSE}" for i in INPUTS)
    pulse = ["--pulse",",".join(drives)] if drives else []
    return subprocess.check_output([binary,"recovery",model,"path",*block(removed),*pulse],
                                   input=DRIVE,text=True)


def collect(binary,entry):
    with TemporaryDirectory() as d:
        path = Path(d)/"ring.nvt"
        subprocess.run([binary,"hemispheres","19080","16","0","ring",path],check=True,capture_output=True)
        if digest(path)!=entry["model"]:
            raise ValueError("different graph")
        cases = []
        for port,dose,removed in settings():
            a,b = [record(binary,path,port,dose,removed,active) for active in (False,True)]
            cases.append(dict(port=port,dose=dose,removed=removed,baseline=a,stimulated=b))
        if (cases[DOSES.index(.05)]["stimulated"]!=record(binary,path,RELAY,.05,[],True)
                or digest(path)!=entry["model"]):
            raise ValueError("changed reference after releasing masks")
        return dict(version=1,model=entry["model"],drive=DRIVE,pulse=PULSE,inputs=INPUTS,
                    engine=digest(binary),cases=cases)


def report(data,entry,baseline):
    if (data["version"]!=1 or data["model"]!=entry["model"] or data["drive"]!=DRIVE
            or data["pulse"]!=PULSE or data["inputs"]!=INPUTS):
        raise ValueError("different stimulus or model")
    for record_,args in zip(data["cases"],settings(),strict=True):
        port,dose,removed = args
        if [record_[k] for k in ("port","dose","removed")]!=[port,dose,removed]:
            raise ValueError("missing intervention")
        if not dose and (record_["baseline"]!=baseline["base"]
                         or record_["stimulated"]!=baseline["active"][1]):
            raise ValueError("different original response")
        a,b = [parse(record_[k]) for k in ("baseline","stimulated")]
        delta = b-a
        if (np.any(delta[0]) or not delta[1,SOURCE] or np.any(delta[:3,TARGETS])
                or np.any(delta[3,[i for i in TARGETS if i!=TARGET]])):
            raise ValueError("unexpected path")
        yield (port,dose,removed,a[2,RELAY],b[2,RELAY],delta[3,TARGET])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--binary",type=Path)
    args = parser.parse_args()
    graphs = dialog_roles.read(args.folder/"graphs-19080.json.gz")
    verify(graphs)
    entry,base = locate(graphs,dialog_roles.read(args.folder/"paths-19080.json.gz"))
    path = args.folder/"relay-19080.json.gz"
    if args.binary:
        data = collect(args.binary,entry)
        list(report(data,entry,base))
        if not path.exists():
            dialog_roles.write(path,data)
        elif dialog_roles.read(path)["cases"]!=data["cases"]:
            raise ValueError("different case in repeat")
    print("port pulse blocked relay_control relay_stimulated delta_target")
    for row in report(dialog_roles.read(path),entry,base):
        print(*row)


if __name__=="__main__":
    main()
