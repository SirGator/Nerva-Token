"""Change one early fact, keeping the rest identical, and generate both answers."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from statistics import median

import assistant_run as engines
import dialog_practice as practice
from german_reading import Case


PASSAGE=[
    "Die Sonne scheint.",
    "Im Hof liegt ein kleiner roter Ball.",
    "Ein Fenster steht offen.",
    "Neben der Tür rauscht der Wind im Laub.",
    "Hinter dem Zaun parkt ein Lieferwagen.",
    "Auf der Straße ist wenig los.",
    "Aus der Küche duftet es nach frischem Brot.",
    "Der Briefkasten ist leer.",
]
SIZES=(0,1,2,4,8)


def panel():
    clean={q:(s,a) for _,s,q,a in practice.inventory()}
    for n in SIZES:
        pad="".join(" "+s for s in PASSAGE[:n])
        for i,name in enumerate(practice.NAMES):
            current=practice.NAMES[i^1]
            for what in ("fact","earlier","latest"):
                # One held pair and one familiar pair for each intervention.
                # In each task only the causally relevant answer is changed.
                for side in range(2):
                    other=practice.NAMES[i^3]
                    if what=="fact":
                        a=str((i+4+5*side)%10)
                        start=f"{name} hat die Nummer {a}."
                        end=" Nenne die Nummer."
                    else:
                        earlier=other if side and what=="earlier" else name
                        latest=other if side and what=="latest" else current
                        start=f"Früher {earlier}."
                        if what=="earlier":
                            end=f" Jetzt {latest}. Wer war es vorher?"
                            a=earlier
                        else:
                            end=f" Jetzt {latest}. Wer ist es aktuell?"
                            a=latest
                    if clean[start+end]!=(("train" if side else "pair"),a):
                        raise ValueError("unexpected clean source")
                    q=start+pad+end
                    if n and q in clean:
                        raise ValueError("interruption is not new")
                    yield Case(f"{n}-{i}-{what}-{side}",q,16),what,n,a


def report(result):
    groups={}
    prefixes={}
    total=Counter()
    for (case,what,n,a),out in zip(panel(),result["records"],strict=True):
        if (case.key,case.prompt)!=(out["key"],out["prompt"]) or not 1<=out["tokens"]<=case.limit:
            raise ValueError("unexpected generated answer")
        hit=out["stop"]=="stop" and out["text"]==a
        groups.setdefault((what,n),[]).append(hit)
        prefixes.setdefault(n,[]).append(out["prompt_tokens"])
        total[out["stop"]]+=1
    print(result["model"],result["elapsed_s"],result["peak_rss_kib"],dict(total))
    print("added sentences, median additional tokens, held/trained/both of 16 for fact, earlier, latest")
    for n in SIZES:
        print(n,median(x-y for x,y in zip(prefixes[n],prefixes[0],strict=True)),end="")
        for what in ("fact","earlier","latest"):
            group=groups[what,n]
            x,y=group[::2],group[1::2]
            print("",sum(x),sum(y),sum(a and b for a,b in zip(x,y,strict=True)),end="")
        print()


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path)
    cli.add_argument("--model",dest="checkpoint",type=Path)
    cli.add_argument("--binary",type=Path,default=Path("target/release/examples/neural_dialog"))
    cli.add_argument("--device",type=int)
    cli.set_defaults(plain=False)
    args=cli.parse_args()
    if args.checkpoint:
        if args.archive.exists():
            cli.error("use a new path")
        args.label=args.archive.name.split(".")[0]
        result=engines.direct(args,[case for case,*_ in panel()])
        report(result)
        with args.archive.open("xb") as f:
            f.write(gzip.compress(json.dumps(result,ensure_ascii=False,separators=(",",":")).encode(),mtime=0))
    else:
        report(json.loads(gzip.decompress(args.archive.read_bytes())))
