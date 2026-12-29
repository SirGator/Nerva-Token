"""Independent short German practice examples and reproducible development splits."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess

from dialog_position import WORDS, examples

NAMES = "Lina Anton Lena Ben Selma Finn Udo Eva Max Lea Vera Timo Paula Nils Zoe Erik".split()
ITEMS = "Tasche Tau Tisch Tee Tafel Wagen Wand Tuch Schirm Glas Box Schlaf Stift Hund Koffer Baum".split()
SYMBOLS = ["d","k","a","b","z","m","u","i","n","x","y","w"]


def rows():
    for split,_,_,_,_,q,a in examples():
        yield "position",split,q,a

    for i,word in enumerate(WORDS+ITEMS+NAMES):
        for op,(commands,src,target) in enumerate((
            (("Kleine Buchstaben","Schreibe klein","Kleinschreibung","Alles klein bitte","Nur Kleinbuchstaben"),
             word.upper(),word.lower()),
            (("Große Buchstaben","Schreibe groß","Großschreibung","Alles groß bitte","Nur Großbuchstaben"),
             word.lower(),word.upper()),
            (("Kopiere","Wiederhole","Unverändert","Exakte Kopie","Gib das Wort wieder"),word,word),
            (("Anfangsbuchstabe","Erster Buchstabe","Wie beginnt das Wort","Nenne den ersten Buchstaben",
              "Nur der erste Buchstabe"),word,word[0]),
            (("Endbuchstabe","Letzter Buchstabe","Wie endet das Wort","Nenne den letzten Buchstaben",
              "Nur der letzte Buchstabe"),word,word[-1]),
            (("Buchstabenanzahl","Länge","Zähle die Buchstaben","Wie lang ist das Wort",
              "Zahl der Buchstaben"),word,str(len(word))),
        )):
            for k,cmd in enumerate(commands):
                # Held wording and held combinations of familiar commands with familiar words.
                split="language" if k==4 else "pair" if (i+op)%4==k else "train"
                yield "word",split,f"{cmd}: {src}",target

    for i,name in enumerate(NAMES):
        for n in range(10):
            split="pair" if n==(i+4)%10 else "train"
            item=ITEMS[(i+3*n)%len(ITEMS)]
            info=f"{name} hat die Nummer {n}."
            for cmd,target in [("Nenne die Nummer.",str(n)),("Nenne den Namen.",name)]:
                yield "fact",split,info+" "+cmd,target
            yield "fact",split,f"Welcher Nummer ist {name} zugeordnet? Eintrag: {name} = {n}",str(n)
            yield "json",split,f"Als JSON mit name und nr: {name}, {n}",json.dumps({"name":name,"nr":n},separators=(",",":"))
            yield "json",split,f"Gib ein JSON-Array aus Name und Zahl aus: {name} {n}",f'["{name}",{n}]'
            yield "json",split,f"JSON mit ware und menge für {item} mal {n}",json.dumps(
                {"ware":item,"menge":n},separators=(",",":"))
            yield "fact","language",info+" Wer hat diese Nummer?",name
            yield "json","language",f"Name {name}, Nummer {n}. Bitte JSON mit name und nr.",json.dumps(
                {"name":name,"nr":n},separators=(",",":"))

    for i,a in enumerate(NAMES):
        for j,b in enumerate(NAMES):
            if i==j:
                continue
            split="pair" if j==(i^1) else "train"
            yield "change",split,f"Früher {a}. Jetzt {b}. Wer war es vorher?",a
            yield "change",split,f"Früher {a}. Jetzt {b}. Wer ist es aktuell?",b
            yield "change",split,f"Schichtplan: {a}. Geändert auf {b}. Wer hat nun Dienst?",b
            if split=="pair":
                yield "change","language",f"Erst {a}, dann {b}. Wer hat jetzt Dienst?",b
                yield "change","language",f"Erst {a}, dann {b}. Wer hatte vorher Dienst?",a

    for a in range(10):
        for b in range(10):
            split="pair" if b==(a+3)%10 else "train"
            for op,word,result in [("+","plus",a+b),("-","minus",a-b),("*","mal",a*b)]:
                yield "math",split,f"Berechne {a} {op} {b}.",str(result)
                yield "math",split,f"Wie viel ist {a} {word} {b}?",str(result)
                yield "python",split,f"Python-Ausgabe: print({a} {op} {b})",str(result)
                if split=="pair":
                    yield "math","language",f"Was ergibt {a} {op} {b}?",str(result)
            yield "math",split,f"Ist {a} kleiner als {b}? Ja oder Nein.", "Ja" if a<b else "Nein"
            yield "python",split,f"Python-Ausgabe: print({a} > {b})",str(a>b)
            yield "python",split,f"Python-Ausgabe: print(max({a}, {b}))",str(max(a,b))
            yield "python",split,f"Python-Ausgabe: print(min({a}, {b}))",str(min(a,b))

    for i,sym in enumerate(SYMBOLS):
        for n in range(1,10):
            split="pair" if n==1+i%9 else "train"
            for op,verb,desc in [("+","plus","addiere"),("-","minus","subtrahiere"),("*","mal","multipliziere mit")]:
                target=f"{sym} {op} {n}"
                yield "expression",split,f"Python-Ausdruck für {sym} {verb} {n}", target
                yield "expression",split,f"Python: Starte mit {sym} und {desc} {n}. Nur der Ausdruck.",target
                if split=="pair":
                    yield "expression","language",f"Schreibe {sym} {verb} {n} als Python-Ausdruck.",target
            yield "expression",split,f"Python-Ausdruck: Ist {sym} größer als {n}?",f"{sym} > {n}"
            yield "expression",split,f"Python-Ausdruck: Element mit Index {n} aus {sym}",f"{sym}[{n}]"


def inventory():
    data=list(rows())
    if len(set(r[2] for r in data))!=len(data):
        raise ValueError("ambiguous or repeated prompt")
    if any(not q or not a or split not in ("train","pair","language") for _,split,q,a in data):
        raise ValueError("empty field or unexpected split")
    return data


def escape(s):
    return s.replace("\\","\\\\").replace("\n","\\n").replace("\r","\\r").replace("\t","\\t")


def write(directory):
    data=inventory()
    directory.mkdir(parents=True,exist_ok=True)
    file=directory/"train.tsv"
    with file.open("x",encoding="utf-8") as f:
        for _,split,q,a in data:
            if split=="train":
                print(escape(q),escape(a),sep="\t",file=f)
    print(hashlib.sha256(file.read_bytes()).hexdigest())
    print(Counter(r[1] for r in data),Counter(r[0] for r in data if r[1]=="train"))


def development():
    return [r for r in inventory() if r[1]!="train" or
            int.from_bytes(hashlib.sha256(r[2].encode()).digest()[:2],"big")%16==0]


def run(ckpt,binary,device):
    data=development()
    cmd=[binary]+([] if device is None else ["--device",str(device)])+["batch",ckpt]
    prompts="".join("32\t"+q.encode().hex()+"\n" for _,_,q,_ in data)
    proc=subprocess.run(cmd,text=True,input=prompts,capture_output=True)
    if proc.returncode:
        raise RuntimeError(proc.stderr)
    results=[]
    for (group,split,q,a),line in zip(data,proc.stdout.splitlines(),strict=True):
        reason,n,m,hexadecimal,ids=line.split("\t")
        text=bytes.fromhex(hexadecimal).decode(errors="replace")
        results.append(dict(group=group,split=split,prompt=q,target=a,text=text,stop=reason,
                    prefix=int(n),count=int(m),correct=text==a and reason=="stop"))
    return results


def report(records):
    for split in ("train","pair","language"):
        subset=[r for r in records if r["split"]==split]
        counts=Counter(r["group"] for r in subset)
        ok=Counter(r["group"] for r in subset if r["correct"])
        print(split,sum(ok.values()),"/",len(subset)," ".join(f"{k}={ok[k]}/{n}" for k,n in counts.items()),
              "stops",Counter(r["stop"] for r in subset))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    cli.add_argument("--model",type=Path)
    cli.add_argument("--device",type=int)
    cli.add_argument("--binary",type=Path,default=Path("target/release/examples/neural_dialog"))
    args=cli.parse_args()
    if args.model is None:
        write(args.directory)
    else:
        results=run(args.model,args.binary,args.device)
        with (args.directory/(args.model.stem+".json")).open("x",encoding="utf-8") as f:
            print(json.dumps(results,ensure_ascii=False),file=f)
        report(results)
