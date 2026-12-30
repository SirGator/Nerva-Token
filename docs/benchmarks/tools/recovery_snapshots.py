"""Audit local NVDSTEP1 repetitions, including optimizer state and interrupted prefixes."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from struct import unpack
import subprocess
from tempfile import TemporaryDirectory

from assistant_run import digest
import dialog_roles
from recovery.confirmation import BRANCHES, SEEDS
from recovery.tasks import WORLDS


def untimed(raw):
    """Match examples/neural_dialog/snapshot.rs. The last header field is State.seconds."""
    body, trailer = raw[:-32], raw[-32:]
    if body[:8]!=b"NVDSTEP1" or sha256(body).digest()!=trailer:
        raise ValueError("unrecognized or corrupt training snapshot")
    n = int.from_bytes(body[8:12],"little")
    end = 12+n
    if not 8<n<=4096 or end>=len(body):
        raise ValueError("invalid training header size")
    seconds, = unpack("<d",body[end-8:end])
    if not isfinite(seconds) or seconds<0:
        raise ValueError("invalid elapsed time")
    # Keep header length, every other field and all bytes of the checkpoint.
    return body[:end-8]+body[end:]


def compare(stage, replay, *, binary=None):
    """A complete repeat must have every epoch. A restart can only have a contiguous prefix."""
    reference = dialog_roles.read(stage/"stage.json.gz")
    n = len(reference["exports"])
    files = sorted((replay/"saves").glob("*.nvs"))
    repeat = None if binary else dialog_roles.read(replay/"stage.json.gz")
    if (not files or len(files)>n or (repeat and len(files)!=n)
            or (binary and reference["engine"]!=digest(binary))):
        raise ValueError("missing checkpoints or mismatched engine")
    identity = sha256()
    with TemporaryDirectory() as temp:
        for i,path in enumerate(files):
            filename = f"epoch-{i:06}.nvs"
            a = stage/"saves"/filename
            if (path.name!=filename or digest(a)!=reference["snapshots"][filename]
                    or (repeat and digest(path)!=repeat["snapshots"][filename])):
                raise ValueError(f"unverified checkpoint {path}")
            x = untimed(path.read_bytes())
            if untimed(a.read_bytes())!=x:
                raise ValueError(f"training state differs at {path}")
            identity.update(sha256(x).digest())
            name = f"{i}.nvt"
            dest = replay/name
            if binary:
                dest = Path(temp)/name
                subprocess.run([binary,"freeze",path,dest],check=True,capture_output=True)
            match = reference["exports"][i]
            if (digest(dest)!=match or digest(stage/name)!=match
                    or (repeat and match!=repeat["exports"][i])):
                raise ValueError(f"export mismatch {path}")
    return dict(graph=stage.parent.name, branch=stage.name, saves=len(files),
                states_sha256=identity.hexdigest(), last_export=match)


def interrupted(folder, binary, through=None):
    rows = []
    for job in sorted(folder.glob("[0-9]*-*/.*/run")):
        if through is not None and int(job.parent.parent.name.split("-")[0])>through:
            continue
        # Temporary directories are .<arm>-<random>/run. Arm names may include hyphens.
        stages = [p for p in job.parent.parent.iterdir()
                  if (p/"stage.json.gz").is_file() and job.parent.name.startswith("."+p.name+"-")]
        if not stages:
            raise ValueError(f"retry absent or in progress for {job}")
        rows.append(compare(max(stages,key=lambda p:len(p.name)),job,binary=binary))
    if not rows:
        raise ValueError("no archived partial attempts")
    return sorted(rows,key=lambda r:(r["graph"],r["branch"],r["saves"],r["states_sha256"]))


def repeated(folder, replica, seed):
    if seed not in SEEDS:
        raise ValueError("unknown start")
    return [compare(folder/f"{seed}-{m}"/arm,replica/f"{seed}-{m}"/arm)
            for m in WORLDS for arm in BRANCHES]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seed", type=int, default=SEEDS[0])
    parser.add_argument("--through", type=int, help="last completed start to check for retries")
    method = parser.add_mutually_exclusive_group(required=True)
    method.add_argument("--replica", type=Path, help="directory of a completed original-grammar repeat")
    method.add_argument("--retry-binary", type=Path, help="re-export all stored partial attempts")
    args = parser.parse_args()
    if args.replica:
        rows = repeated(args.folder,args.replica,args.seed)
    else:
        rows = interrupted(args.folder,args.retry_binary,args.through)
    print(json.dumps(dict(snapshots=sum(r["saves"] for r in rows), branches=rows),indent=2))


if __name__=="__main__":
    main()
