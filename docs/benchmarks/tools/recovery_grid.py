"""Cross-check uniform training logs, irregular readout points and local saved updates."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from math import isfinite
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from assistant_run import digest
import dialog_roles
from recovery.experiment import VERSION
from recovery.history import grid
from recovery.schedule import BATCH
from recovery.tasks import WORLDS
from recovery_snapshots import untimed


def audit_curve(record):
    """The log samples equal step intervals. The response checkpoints can be denser early."""
    arm = record["arm"]
    n = record["plan_spec"]["epochs"]
    log = record["curve"]
    total = int(log[-1]["update"])
    points = grid(arm["lesson"],total,n)
    if n!=16 or len(log)!=n or len(record["exports"])!=n+1 or total%n:
        raise ValueError("unexpected study schedule")
    elapsed = transitions = 0
    for i, t in enumerate(log,1):
        step = total*i//n
        end = next(j for j,u in enumerate(points) if u>=step)
        phase = "Development" if i<=4 else "Consolidation" if i<=8 else "FineTuning"
        if arm["mode"]=="continue":
            phase = "FineTuning"
        if (t["phase"]!=phase or int(t["epoch"])!=end or int(t["update"])!=step
                or int(t["targets"])!=2*BATCH*step or int(t["transitions"])<=transitions
                or int(t["neurons"])!=78 or int(t["edges"])!=1557
                or any(int(t[k]) for k in ("born","relays","formed","pruned","retired"))
                or any(not isfinite(float(v)) for k,v in t.items() if k!="phase")
                or float(t["train_nll"])<0 or float(t["seconds"])<elapsed):
            raise ValueError(f"invalid learning curve at {record['name']} row {i}")
        transitions, elapsed = int(t["transitions"]),float(t["seconds"])
    if transitions+2*BATCH*total!=record["exposure"]["ticks"]:
        raise ValueError("unexpected training dose")
    return points


def check_state(stage, record, binary, points, dest):
    """Compare every saved step to Rust's independent reading, including zero and the endpoint."""
    files = [f"epoch-{i:06}.nvs" for i in range(len(points))]
    if set(files)!=set(record["snapshots"]):
        raise ValueError("different saved epochs")
    identity = sha256()
    for epoch,(name,u) in enumerate(zip(files,points,strict=True)):
        saved = stage/"saves"/name
        raw = saved.read_bytes()
        if sha256(raw).hexdigest()!=record["snapshots"][name]:
            raise ValueError(f"wrong snapshot {saved}")
        identity.update(sha256(untimed(raw)).digest())
        frozen = dest/f"{epoch}.nvt"
        run = subprocess.run([binary,"freeze",saved,frozen],capture_output=True,check=True,text=True)
        if (run.stderr.strip()!=f"frozen epoch={epoch} updates={u}"
                or digest(frozen)!=record["exports"][epoch]
                or digest(stage/frozen.name)!=record["exports"][epoch]):
            raise ValueError(f"saved dose or exported bytes differ for {saved}")
    return identity.digest()


def audit(path, *, models=None, binary=None):
    if (models is None)!=(binary is None):
        raise ValueError("supply both binary and model folder for replay")
    data = dialog_roles.read(path)
    pilots = data["seeds"]
    arms = data["arms"]
    if (data["version"]!=VERSION or not pilots or len(set(pilots))!=len(pilots)
            or not arms or len(set(arms))!=len(arms)):
        raise ValueError("unknown or unbalanced series")
    instrument = digest(binary) if binary else None
    stages = count = early = 0
    states = sha256()
    for (seed,m),study in zip(product(pilots,WORLDS),data["runs"],strict=True):
        if tuple(study)!=tuple(arms):
            raise ValueError("incomplete or reordered branches")
        for arm,record in study.items():
            w = record["world"]
            if (record["name"]!=arm or w["seed"]!=seed or w["mapping"]!=m
                    or record["plan_spec"]!=data["plan"]):
                raise ValueError("different training condition")
            points = audit_curve(record)
            stages += 1
            count += len(points)
            if record["arm"]["lesson"].startswith("early-"):
                early += len(points)
            if models:
                if instrument!=record["engine"]:
                    raise ValueError("use the original training binary")
                with TemporaryDirectory() as d:
                    directory = models/f"{seed}-{m}"/arm
                    state = check_state(directory,record,binary,points,Path(d))
                    states.update(state)
    return dict(block=path.name,sha256=digest(path),stages=stages,points=count,irregular=early,
                engine=instrument,states_sha256=states.hexdigest() if models else None)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archives",type=Path,nargs="+")
    parser.add_argument("--models",type=Path)
    parser.add_argument("--binary",type=Path)
    args = parser.parse_args()
    for path in args.archives:
        result = audit(path,models=args.models,binary=args.binary)
        print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()
