"""Prior text and local writing with a fixed question plan and direct ports."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import subprocess
import sys

import dialog_gate as gate
import dialog_history as history
import dialog_practice as practice
import dialog_results as audit
import dialog_train as jobs
import german_reading as german

DIGEST="a0db9902f2def23d8875356cf8f9f2e3a0b4ed1822f8b6718acf2e13c8d30255"
WRITES=["--writes",0.65,-0.5,12,-6,-12]


def background(root):
    # No test data, questions, reference spans or model completions enter training.
    docs={" ".join(c.split()) for _,c,_,_ in german.source(root,"train")}
    docs=sorted((s for s in docs if 300<=len(s.encode())<=1800),
                key=lambda s:german.sha("NERVA-background-1/"+s))
    out="".join(s+"\n" for s in docs[:512])
    if german.sha(out)!=DIGEST:
        raise ValueError("background material changed")
    return out


def plans(seed):
    base=gate.settings(seed,(-1,4,-0.5))
    noise=["--background","background.txt",32]
    yield "plain",base
    yield "local",base+WRITES
    yield "history",base+noise
    yield "combined",base+noise+WRITES


def inspect(root,name,checkpoint,binary):
    out=root/(name+".json.gz")
    # Keep both generations and costs. Run CPU history tests concurrently
    # with later training jobs on CUDA. Each trial starts from the same
    # history branch and generates the complete answer.
    cmd=[sys.executable,"-B",Path(history.__file__),out,"--binary",binary,"--model",checkpoint]
    subprocess.run(cmd,check=True)
    return json.loads(gzip.decompress(out.read_bytes()))


def train(root,data,binary,archive,seed,device):
    if archive.exists() or root.exists():
        raise FileExistsError("use new training paths")
    text=background(data)
    practice.write(root)
    with (root/"background.txt").open("x",encoding="utf-8") as f:
        f.write(text)
    with ThreadPoolExecutor(1) as cpu:
        scores={}
        for name,recipe in plans(seed):
            checkpoint=jobs.train(root,recipe,binary=binary,device=device)
            rows=practice.run(checkpoint,binary,device)
            with checkpoint.with_suffix(".json").open("x",encoding="utf-8") as f:
                print(json.dumps(rows,ensure_ascii=False),file=f)
            practice.report(rows)
            scores[name]=cpu.submit(inspect,root,name,checkpoint,binary)
    path=root/"practice.json.gz"
    audit.export("practice",root,path)
    package=json.loads(gzip.decompress(path.read_bytes()))
    package.update(histories={name:f.result() for name,f in scores.items()},seed=seed)
    report(package)
    with archive.open("xb") as f:
        f.write(gzip.compress(json.dumps(package,ensure_ascii=False,separators=(",",":")).encode(),mtime=0))


def report(package):
    import contextlib,io
    with contextlib.redirect_stdout(io.StringIO()):
        audit.report(package)
    index={tuple(r["metadata"]["settings"]):r for r in package["results"]}
    plans_by_name=dict(plans(package["seed"]))
    if set(plans_by_name)!=package["histories"].keys() or len(index)!=len(plans_by_name):
        raise ValueError("wrong number of trials")
    costs={}
    primary={}
    print("model pair wording expression-pair expression-wording fresh fact-256 fact-1024 prose-16 prose-256 prose-1024")
    for name,args in plans_by_name.items():
        trial=package["histories"][name]
        model=index[tuple(map(str,args))]
        meta=model["metadata"]
        curve=model["curve"][-1]
        noisy="--background" in args
        if (trial["model"]!=meta["sha256"] or trial["engine"]!=meta["engine_sha256"]
                or "write_override" in trial or trial["device"] is not None
                or meta.get("background_sha256")!=(DIGEST if noisy else None)):
            raise ValueError("unexpected checkpoint, binary, input or inference policy")
        costs[name]=int(curve["transitions"])
        if int(curve["targets"])!=255000 or noisy!=(costs[name]>951144):
            raise ValueError("the answer budget or background token count changed")
        with contextlib.redirect_stdout(io.StringIO()):
            summaries=history.summarize(trial)
        long=next(t for t in trial["trials"] if (t["source"],t["length"],t["mode"])==("prose",1024,"intact"))
        primary[name]={i for i,((_,_,a),(reason,_,raw,_)) in
                       enumerate(zip(history.panel(),long["rows"],strict=True))
                       if reason=="stop" and bytes.fromhex(raw)==a.encode()}
        def right(source,n):
            return summaries[source,n,"intact"][0]
        expr,lang_expr,pair,wording,*_=gate.metrics(model["answers"])
        print(name,pair,wording,expr,lang_expr,right("fact",0),right("fact",256),right("fact",1024),
              right("prose",16),right("prose",256),right("prose",1024))
        print("resources",costs[name],curve["train_nll"],meta["elapsed_s"],meta["peak_rss_kib"],
              meta["sampled_peak_mib"],trial["elapsed_s"],trial["peak_rss_kib"])
        for text in history.TEXT:
            for n in (16,64,256,1024):
                print(name,text,n,*summaries[text,n,"intact"])
    for other in ("plain","local","history"):
        a,b=primary[other],primary["combined"]
        print("combined vs",other,"gained",len(b-a),"lost",len(a-b),"both",len(a&b))
    if costs!={"plain":951144,"local":951144,"history":1503376,"combined":1503376}:
        raise ValueError("unequal transition budget inside a contrast")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path)
    cli.add_argument("--train",type=Path)
    cli.add_argument("--data",type=Path)
    cli.add_argument("--binary",type=Path,default=Path("target/release/examples/neural_dialog"))
    cli.add_argument("--seed",type=int,default=16452)
    cli.add_argument("--device",type=int,default=0)
    args=cli.parse_args()
    if args.train:
        if args.data is None:
            cli.error("--train requires --data")
        train(args.train,args.data,args.binary,args.archive,args.seed,args.device)
    else:
        report(json.loads(gzip.decompress(args.archive.read_bytes())))
