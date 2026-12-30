"""Compare a rebuild with a registered trial without treating it as another observation."""
from argparse import ArgumentParser
import json
from pathlib import Path

from recovery.assessment import read_diagnostics
from recovery.confirmation import BRANCHES, PLAN, SEEDS
from recovery.records import read
from recovery.tasks import WORLDS
from recovery_snapshots import repeated as repeated_states


def compare_world(original, repeated):
    panels = responses = 0
    for key in ("arm", "exposure", "settings", "train", "exports", "world", "plan"):
        if original[key] != repeated[key]:
            raise ValueError(f"{key} mismatch in {original['name']}")
    a, b = original["observations"], repeated["observations"]
    if a.keys() != b.keys():
        raise ValueError("different evaluation panels")
    for label in a:
        for x,y in zip(a[label], b[label], strict=True):
            for key in ("epoch", "sha256", "options", "questions", "outputs"):
                if x[key] != y[key]:
                    raise ValueError(f"{key} mismatch in {original['name']} {label}")
            panels += 1
            responses += len(x["outputs"])//2
    return len(original["exports"]), panels, responses


def comparable(x):
    """Cost, process identity and elapsed time can differ on a new build."""
    if isinstance(x, dict):
        return {k:comparable(v) for k,v in x.items()
                if k not in ("cpu_s", "elapsed_s", "peak_rss_kib", "engine")}
    if isinstance(x, list):
        return [comparable(v) for v in x]
    return x


def compare(folder, replica, seed, *, probes=False, states=False, cells=None):
    if seed not in SEEDS:
        raise ValueError("unregistered start")
    first = SEEDS[(seed-SEEDS[0])//3*3]
    stages = []
    for path in (folder/f"study-{first}.json.gz", replica/"study.json.gz"):
        plan, rows = read([path], seeds=[seed])
        if plan != PLAN or set(rows[seed]) != set(BRANCHES):
            raise ValueError("different training plan")
        stages.append(rows[seed])
    original, repeated = stages
    totals = [compare_world(original[k][m], repeated[k][m]) for k in BRANCHES for m in WORLDS]
    exports, panels, answers = map(sum, zip(*totals))
    result = dict(seed=seed, stages=len(totals), exports=exports, panels=panels, answers=answers,
                  training=[s["A"]["12"]["engine"] for s in stages])
    if states:
        rows = repeated_states(folder,replica,seed)
        if sum(r["saves"] for r in rows)!=exports:
            raise ValueError("incomplete optimizer comparison")
        result.update(snapshots=exports,states=rows)
    if cells and not probes:
        raise ValueError("cell checks need the replicated calibration")
    if probes:
        ref = read_diagnostics([folder/f"{k}-{first}.json.gz" for k in ("probes","checks")])[seed]
        trial = read_diagnostics([replica/"diagnostics.json.gz"])[seed]
        if ref.keys() != trial.keys():
            raise ValueError("different diagnostics")
        for kind in sorted(ref):
            for m in WORLDS:
                if comparable(ref[kind][m]) != comparable(trial[kind][m]):
                    raise ValueError(f"probe differs for {kind} {seed} {m}")
        result.update(diagnostic=[s["signals"]["12"]["engine"] for s in (ref, trial)],
                      kinds=sorted(ref))
        if cells:
            from recovery_cells import KIND, one
            expected = read_diagnostics([folder/f"cells-{first}.json.gz"])[seed][KIND]
            for m in WORLDS:
                data = one(replica,cells,trial["robustness"][m],trial["signals"][m],verbose=False)
                if comparable(expected[m])!=comparable(data):
                    raise ValueError(f"paired intervention differs for {seed} {m}")
            result["kinds"].append(KIND)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("replica", type=Path)
    parser.add_argument("--seed", type=int, default=SEEDS[0])
    parser.add_argument("--probes", action="store_true")
    parser.add_argument("--states", action="store_true", help="compare local optimizer snapshots")
    parser.add_argument("--cells", type=Path, help="replay paired cell blocks with this instrument")
    args = parser.parse_args()
    print(json.dumps(compare(args.folder,args.replica,args.seed,probes=args.probes,
                             states=args.states,cells=args.cells),indent=2))


if __name__ == "__main__":
    main()
