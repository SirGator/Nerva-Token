"""Ablate prompt state and supply correct year prefixes on development questions only."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import dialog_teacher as teacher
import german_years as years


MODES=("intact","cells","traces","empty")


def entropy(symbols):
    counts=Counter(symbols)
    n=sum(counts.values())
    return -math.fsum((k/n)*math.log(k/n) for k in counts.values())


def record(args):
    parts=years.inventory(args.data)
    rows=parts["dev"]
    train=[r.year+"#" for r in parts["train"]]
    result=dict(signature=years.signature(rows),engine=teacher.engines.digest(args.binary),
                graph=teacher.engines.digest(args.checkpoint),device=args.device,
                entropy_pooled=entropy("".join(train)),
                entropy_position=math.fsum(map(entropy,zip(*train,strict=True)))/5,
                conditions={})
    for mode in MODES:
        trials=[(mode,r.case().prompt,r.year) for r in rows]
        costs,obs=teacher.score(args.binary,args.checkpoint,args.device,trials,args.signals)
        results=[]
        for r,(n,scores) in zip(rows,obs,strict=True):
            if [s[0] for s in scores]!=[ord(x)+2 for x in r.year]+[1]:
                raise ValueError("the tokenizer did not use four digits and a stop")
            results.append(scores)
        condition=dict(costs=costs,prefix_tokens=sum(n for n,_ in obs),
                       decisions=[teacher.summary(col) for col in zip(*results,strict=True)],
                       exact=sum(all(a==b for a,b,*_ in trial) for trial in results))
        result["conditions"][mode]=condition
    return result


def report(result):
    if (result["signature"]!=years.SIGNATURES["dev"] or set(result["conditions"])!=set(MODES)
            or len({c["prefix_tokens"] for c in result["conditions"].values()})!=1):
        raise ValueError("unexpected development sample or interventions")
    print("empirical train entropy pooled/position",result["entropy_pooled"],result["entropy_position"])
    for mode in MODES:
        x=result["conditions"][mode]
        scores=x["decisions"]
        if len(scores)!=5 or min(x["costs"]["peak_rss_kib"],x["costs"]["elapsed_s"])<=0:
            raise ValueError("missing decisions or costs")
        print(mode,"correct targets",sum(s["correct"] for s in scores),"exact",x["exact"],
              "mean nll",round(math.fsum(s["loss"] for s in scores)/5,6),
              "s KiB",x["costs"]["elapsed_s"],x["costs"]["peak_rss_kib"])
        print("position correct winner count distinct mean loss/rank/gap")
        for i,s in enumerate(scores):
            if not (s["n"]==104 and 0<=x["exact"]<=s["correct"]<=s["n"]
                    and 1<=s["distinct"]<=s["n"] and 1<=s["frequency"]<=s["n"]
                    and 0<=s["gap"]<=s["loss"]+1e-5 and s["rank"]>=1):
                raise ValueError("invalid year statistics")
            extra=[]
            if "winner_high" in s:
                extra=["target/winner >=0.999",s["target_high"],s["winner_high"]]
            print(i+1,s["correct"],s["winner"],s["frequency"],s["distinct"],
                  *(round(s[k],6) for k in ("loss","rank","gap")),*extra)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path)
    cli.add_argument("--data",type=Path)
    cli.add_argument("--checkpoint",type=Path)
    cli.add_argument("--binary",type=Path,default=Path("target/release/examples/neural_dialog"))
    cli.add_argument("--device",type=int)
    cli.add_argument("--signals",action="store_true")
    args=cli.parse_args()
    if args.checkpoint is None:
        report(json.loads(args.archive.read_text()))
        return
    if args.archive.exists() or args.data is None:
        cli.error("need fresh output and --data")
    result=record(args)
    report(result)
    with args.archive.open("x") as f:
        print(json.dumps(result,indent=2,sort_keys=True),file=f)


if __name__=="__main__":
    main()
