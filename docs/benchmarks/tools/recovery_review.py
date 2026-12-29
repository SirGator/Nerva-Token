"""Count specific returns and collateral losses under each frozen intervention."""
from argparse import ArgumentParser
import json
from pathlib import Path

from recovery.assessment import linked, read_diagnostics, retrieval_scores, returns, verify_retrieval


def review(data):
    pair = data["retrieval"]
    verify_retrieval(pair)
    a, b = [retrieval_scores(pair,k,"native") for k in ("A","AB")]
    for source in pair["12"]["observations"]:
        for condition in pair["12"]["observations"][source]:
            current = retrieval_scores(pair,source,condition)
            for task in current:
                for unit in ("groups","items"):
                    status=returns(*(getattr(x[task],unit) for x in (a,b,current)))
                    yield dict(source=source,condition=condition,task=task,unit=unit,**status)
    if "reconstruction" in data:
        rec=data["reconstruction"]
        for label in ("alias","no-link","unrelated","contradiction","chain","alias-fact"):
            for novel in ((False,) if label=="alias-fact" else (False,True)):
                task = "fact" if label=="alias-fact" else "new-rule" if novel else "rule"
                for source in rec["12"]["observations"]:
                    x=linked(rec,source,label,novel)
                    status=returns({k:a[task].items[k] for k in x},{k:b[task].items[k] for k in x},x)
                    yield dict(source=source,condition=label,task=task,unit="switch",**status)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("files",type=Path,nargs="+")
    parser.add_argument("--task",default="new-rule")
    parser.add_argument("--source",default="AB")
    parser.add_argument("--all",action="store_true",help="emit all counts as JSON Lines")
    args=parser.parse_args()
    for seed, row in read_diagnostics(args.files).items():
        if not args.all:
            print("seed source task unit condition kept returned kept_gain first_hit at_risk collateral final")
        for r in review(row):
            if args.all:
                print(json.dumps(dict(seed=seed,**r),allow_nan=False))
            elif r["source"]==args.source and r["task"]==args.task:
                print(seed, r["source"], r["task"], r["unit"], r["condition"], r["kept"],r["returned"],
                      r["kept_gain"], r["first_hit"], r["lost"], r["collateral"], r["final"])


if __name__=="__main__":
    main()
