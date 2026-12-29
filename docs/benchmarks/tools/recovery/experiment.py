"""One immutable directory per trained branch with verifiable, reusable observations."""
from dataclasses import asdict
from pathlib import Path
from tempfile import mkdtemp

from assistant_run import digest
import dialog_roles
import dialog_word_steps as steps
from .history import arms, audit, grid, sequence
from .schedule import BATCH, settings
from .score import panel, answers
from .tasks import ALPHABET

VERSION = 1


def snapshot(root, epoch):
    return root / "saves" / f"epoch-{epoch:06}.nvs"


def manifest(root, n):
    return {p.name: digest(p) for p in (snapshot(root, i) for i in range(n + 1))}


def train(root, binary, plan, w, name):
    """Reuse only an intact, matching local run. A failed trial stays in a temp dir."""
    arm = arms(plan)[name]
    dest = root / name
    n = plan.epochs
    parent = root / arm.parent if arm.parent else None
    source = snapshot(parent, n) if parent else None
    desc = dict(version=VERSION, plan_spec=asdict(plan), world=asdict(w), name=name,
                arm=asdict(arm), engine=digest(binary), source=digest(source) if source else None)
    if dest.exists():
        r = dialog_roles.read(dest / "stage.json.gz")
        if (any(r[k] != v for k, v in desc.items()) or r["snapshots"] != manifest(dest, n)
                or any(digest(dest / f"{i}.nvt") != ref for i, ref in enumerate(r["exports"]))
                or digest(dest / "model.nvt") != r["final"]):
            raise ValueError(f"mismatched stage {dest}")
        return r
    rows = sequence(w, plan, arm)
    if len(rows) % n or n % 4:
        raise ValueError("use equal intervals including the phase boundaries")
    opts = settings(w.seed, n)
    tmp = Path(mkdtemp(prefix=f".{name}-", dir=root)) / "run"
    args = [*opts, "--save-initial", str(snapshot(tmp, 0))]
    if parent:
        args += ["--branch", arm.mode, str(source)]
    # The Rust example creates the saves directory for --save-every.
    result = steps.execute(tmp, binary, rows, n, args, checkpoints=grid(arm.lesson, len(rows), n))
    result["settings"] = opts  # branch, source checksum and initial save encoded separately
    exports, costs = [], []
    for i in range(n + 1):
        path, cost = steps.freeze(binary, tmp, i)
        exports.append(digest(path))
        costs.append(cost)
    if exports[-1] != result["final"] or (parent and exports[0] != digest(parent / "model.nvt")):
        raise ValueError(f"discontinuous branch {name}")
    r = dict(**desc, **result, snapshots=manifest(tmp, n), exports=exports,
             freeze=costs, exposure=audit(w, rows))
    check_dose(r, rows)
    dialog_roles.write(tmp / "stage.json.gz", r)
    tmp.rename(dest)
    tmp.parent.rmdir()
    print("trained", w.seed, w.mapping, name, r["final"][:12], flush=True)
    return r


def check_dose(r, rows):
    """Validate supervised mass and true token transitions from the generated lessons."""
    epochs = r["plan_spec"]["epochs"]
    points = grid(r["arm"]["lesson"], len(rows), epochs)
    corpus, plan = steps.prepare(rows, epochs, checkpoints=points)
    curve = r["curve"]
    if (r["train"] != steps.sha(corpus) or r["plan"] != steps.sha(plan)
            or int(curve[-1]["update"]) != len(rows)
            or int(curve[-1]["targets"]) != 2 * len(rows) * BATCH
            or int(curve[-1]["transitions"]) != len(corpus) - len(rows) * BATCH * 3
            or any(int(t[k]) for t in curve for k in ("born", "relays", "formed", "pruned", "retired"))
            or r["exposure"]["ticks"] != int(curve[-1]["transitions"]) + int(curve[-1]["targets"])):
        raise ValueError(f"invalid training trace {r['name']}")


def measure(root, binary, r, w, domain, split, epochs):
    folder = root / r["name"]
    dest = folder / f"{domain}-{split}-{'-'.join(map(str, epochs))}.json.gz"
    cases = panel(w, domain, split)
    if not dest.exists():
        values = [dict(epoch=i, **steps.predict(binary, folder / f"{i}.nvt", cases, ALPHABET,
                                                wait=2)) for i in epochs]
        dialog_roles.write(dest, values)
    values = dialog_roles.read(dest)
    for i, v in zip(epochs, values, strict=True):
        if (v["epoch"] != i or v["sha256"] != r["exports"][i]
                or v["engine_sha256"] != digest(binary) or v["options"] != ["raw", "--response-wait", "2"]):
            raise ValueError("observation on wrong graph")
        answers(v, cases)
    return values


def endpoints(plan, arm):
    n = plan.epochs
    domain = arm.lesson if arm.lesson in ("prior", "new") else "A"
    if arm.lesson.removeprefix("early-") == "untrained":
        domain = "new"
    schedules = {domain: list(range(n + 1))}
    if arm.b or arm.parent in ("AB", "onlyB", "priorB"):
        middle = 14 if arm.lesson.startswith("early-") else n // 2
        schedules["B"] = list(range(n + 1)) if arm.b else [0, middle, n]
    return schedules


def run_graph(root, binary, plan, seed, mapping, names, test):
    w = plan.world(seed, mapping)
    folder = root / f"{seed}-{mapping}"
    folder.mkdir(parents=True, exist_ok=True)
    results = {}
    for name in names:
        arm = arms(plan)[name]
        r = train(folder, binary, plan, w, name)
        obs = {}
        for domain, epochs in endpoints(plan, arm).items():
            obs[domain + "/valid"] = measure(folder, binary, r, w, domain, "valid", epochs)
            if test:
                obs[domain + "/test"] = measure(folder, binary, r, w, domain, "test",
                                              [0, plan.epochs])
        results[name] = dict(**r, observations=obs)
        print("scored", seed, mapping, name, flush=True)
    return results
