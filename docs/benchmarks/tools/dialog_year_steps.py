"""Replay the last two training updates and an earlier point in frozen CPU branches."""
import argparse
import concurrent.futures
import gzip
import json
from pathlib import Path
import time

import dialog_year_tail as tail

e=tail.exp
STEPS=(5275,5278,5279)


def measure(root,binary,history):
    tasks=e.cases()
    def probe(step):
        path=tail.path(root,step)
        digest=e.y.jobs.digest(path)
        if digest!=history["checkpoints"][step-tail.START]:
            raise ValueError("unmatched checkpoint")
        cost,rows=e.teacher.score(binary,path,None,(("intact",c.prompt,c.year) for c in tasks))
        return str(step),dict(sha256=digest,costs=cost,
            records=[e.compact(c,r) for c,r in zip(tasks,rows,strict=True)])
    start=time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        runs=dict(pool.map(probe,STEPS))
    return dict(panel=e.fingerprint(),engine=e.y.jobs.digest(binary),
                elapsed_s=round(time.monotonic()-start,6),runs=runs)


def report(history,final,data):
    if (data["engine"]!=history["meta"]["engine_sha256"] or final["engine"]!=data["engine"]
            or data["panel"]!=e.fingerprint() or final["panel"]!=data["panel"]
            or final["sha256"]!=history["checkpoints"][-1]
            or data["elapsed_s"]<=0 or set(data["runs"])!=set(map(str,STEPS))):
        raise ValueError("missing or inconsistent trajectory")
    print("seconds",data["elapsed_s"])
    print("update NLL train gained lost",*e.y.PROMPTS,"CPU_s wall_s KiB")
    baseline=final["runs"]["000"]["records"]
    for step in (*STEPS,5280):
        if step==5280:
            row=final["runs"]["000"]
        else:
            row=data["runs"][str(step)]
            if row["sha256"]!=history["checkpoints"][step-tail.START]:
                raise ValueError("unmatched model")
        costs=row["costs"]
        scores=e.summary(row["records"],baseline)
        s=scores["train"]
        print(step,round(s["loss"]/5/s["total"],7),s["exact"],s["gained"],s["lost"],
              *(scores[k]["exact"] for k in e.y.PROMPTS),
              *(costs[k] for k in ("cpu_s","elapsed_s","peak_rss_kib")))


def question_hits(records):
    """IDs of complete unseen short answers, including the stop decision."""
    return {c.key for c,row in zip(e.cases(),records,strict=True)
            if c.group=="unseen" and c.frame=="question"
            and row[1:-1]==e.target_tokens(c)}


def recovery(prior,final,treated):
    """Partition treated successes by correctness before and after the update."""
    return (len(treated & (prior-final)),len(treated & prior & final),
            len(treated & (final-prior)),len(treated - (prior|final)))


def compare_last(history,data,interventions):
    prior=data["runs"]["5279"]["records"]
    if (interventions["sha256"]!=history["checkpoints"][-1]
            or interventions["panel"]!=data["panel"] or data["engine"]!=interventions["engine"]):
        raise ValueError("unmatched tail interventions")
    print("against 5279, gained,lost on train,question,long")
    new,old=map(e.values,history["updates"][-1:-3:-1])
    before=question_hits(prior)
    hits={}
    for mask in e.MASKS:
        case=interventions["runs"][mask]
        if e.blend(mask,new,old)!=case["slow"]:
            raise ValueError("not a last-update intervention")
        scores=e.summary(case["records"],prior)
        hits[mask]=question_hits(case["records"])
        print(mask,*(scores[key][metric] for key in ("train","question","long") for metric in ("gained","lost")))
    final=hits["000"]
    print("RGC question total recovered retained gained_at_5280 new_after_intervention")
    for mask,treated in hits.items():
        print(mask,len(treated),*recovery(before,final,treated))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tail",type=Path)
    cli.add_argument("reference",type=Path)
    cli.add_argument("archive",type=Path)
    cli.add_argument("--binary",type=Path,default=Path("target/release/examples/neural_dialog"))
    cli.add_argument("--checkpoints",type=Path)
    cli.add_argument("--last",type=Path)
    args=cli.parse_args()
    history=e.read(args.tail)
    final=e.read(args.reference)
    if args.checkpoints:
        if args.archive.exists():
            cli.error("new archive path required")
        data=measure(args.checkpoints,args.binary,history)
        report(history,final,data)
        with args.archive.open("xb") as f:
            f.write(gzip.compress(json.dumps(data,separators=(",",":")).encode(),mtime=0))
    else:
        data=e.read(args.archive)
        report(history,final,data)
    if args.last:
        compare_last(history,data,e.read(args.last))


if __name__=="__main__":
    main()
