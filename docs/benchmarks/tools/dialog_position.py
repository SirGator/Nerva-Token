"""Instruction transfer on ordered pairs, distinct from the assistant test."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess

WORDS = "Dose Sand Film Salz Turmkorb Holz Buchse Zeile Birke Kamm Kette Ring Welle Möwe Straße Bahn".split()
TASKS = (
    ("Nenne das erste Wort. {a} {b}", "Nenne das letzte Wort. {a} {b}"),
    ("Erstes Wort aus {a} und {b}", "Letztes Wort aus {a} und {b}"),
    ("{a} {b} - welches Wort steht vorn?", "{a} {b} - welches Wort steht hinten?"),
    ("Liste: {a}, {b}. Gib Element eins aus.", "Liste: {a}, {b}. Gib Element zwei aus."),
)
NEW = ("Welche Angabe steht vorn? {a} {b}", "Welche Angabe steht hinten? {a} {b}")


def examples():
    # One held-out pairing per item, in both orders. Every item occurs
    # equally often as the first and the last word in each split.
    for i,a in enumerate(WORDS):
        for j,b in enumerate(WORDS):
            if i==j:
                continue
            valid=(i^1)==j
            for k,templates in enumerate((*TASKS,NEW)):
                if k==len(TASKS) and not valid:
                    continue
                split = ("language" if k==len(TASKS) else "pair") if valid else "train"
                for requested,template in enumerate(templates):
                    yield split,k,i,j,requested,template.format(a=a,b=b),(a,b)[requested]


def write(directory):
    directory.mkdir(parents=True,exist_ok=True)
    with (directory/"train.tsv").open("x",encoding="utf-8") as f:
        for split,_,_,_,_,q,a in examples():
            if split=="train":
                print(q,a,sep="\t",file=f)


def evaluate(checkpoint,binary,device):
    rows=[row for row in examples() if row[0]!="train" or row[3]==(row[2]+2)%len(WORDS)]
    request="".join("8\t"+r[-2].encode().hex()+"\n" for r in rows)
    cmd = [binary]+([] if device is None else ["--device",str(device)])+["batch",checkpoint]
    result=subprocess.run(cmd,input=request,text=True,capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr)
    answers = []
    for row,line in zip(rows,result.stdout.splitlines(),strict=True):
        split,k,i,j,wanted,q,a=row
        reason,prefix,n,raw,ids=line.split("\t")
        text=bytes.fromhex(raw).decode(errors="replace")
        answers.append(dict(split=split,template=k,i=i,j=j,wanted=wanted,
             prompt=q,target=a,text=text,prompt_tokens=int(prefix),tokens=int(n),
             stop=reason,correct=reason=="stop" and text==a))
    return answers


def report(rows):
    for group in ("train","pair","language"):
        subset=[r for r in rows if r["split"]==group]
        print(group, sum(r["correct"] for r in subset),"/",len(subset),
              "pairs",sum(a["correct"] and b["correct"] for a,b in zip(subset[::2],subset[1::2],strict=True)),
              "by prompt",sorted(Counter((r["template"],r["wanted"]) for r in subset if r["correct"]).items()),
              "common",Counter(r["text"] for r in subset).most_common(3),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    cli.add_argument("--binary",type=Path,default=Path("target/release/examples/neural_dialog"))
    cli.add_argument("--device",type=int)
    cli.add_argument("--model",type=Path)
    args=cli.parse_args()
    if args.model is None:
        write(args.directory)
    else:
        results=evaluate(args.model,args.binary,args.device)
        with (args.directory/(args.model.stem+".json")).open("x") as f:
            print(json.dumps(results,ensure_ascii=False),file=f)
        report(results)
