"""Independent prompt pairs with the same Python intent and different formatting instructions."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import assistant_run as engines
import dialog_programs as p


PANEL="1c8ea723c9d61c05e1be8dc1c5dc213fc2f70899286fe91619463201c0693810"
CANDIDATE="228fd87b2dce90dd3d82097bdca879d570299b13407134df9168624a890403d8"
SHORT="vp kw rq ft bz mb jt lk hw zg cf nv rx zy ds gx".split()
LONG="umfang eingang eintrag winkel anfang volumen gewicht auswahl abschlag liste laeufer dauer groesse menge temperatur kennung".split()
COMBINED="zeit_gesamt wert_x preis_summe hoehe_i summe_y k_rest n_i laenge_seite betrag_x p_rest wert_gesamt rest_zeit seite_n x_y gesamt_k summe_preis".split()
GROUPS=("known","number","short","word","joined")
HINTS={"brief":"Nur der Ausdruck, bitte.","clear":"Nur der Ausdruck, ohne Markdown und ohne Erklärung."}


def bodies(j,x,n):
    return (
        (f"Zu {x} sollen {n} addiert werden.",f"Erhöhe den Inhalt von {x} rechnerisch um {n}.",
         f"Was schreibe ich für die Summe von {x} und {n}?",f"Ich will auf {x} noch {n} aufschlagen."),
        (f"Von {x} sollen {n} abgezogen werden.",f"Senke den Wert von {x} rechnerisch um {n}.",
         f"Was schreibe ich für {x} abzüglich {n}?",f"Ich will von {x} genau {n} wegnehmen."),
        (f"Der Wert {x} soll mit {n} multipliziert werden.",f"Berechne {n} mal den Wert von {x}.",
         f"Was schreibe ich für das {n}-Fache von {x}?",f"Ich will das Produkt von {x} und {n}."),
        (f"Gesucht ist {x} durch {n}, auf eine ganze Zahl nach unten abgerundet.",
         f"Runde das Ergebnis der Division von {x} durch {n} nach unten auf eine ganze Zahl ab.",
         f"Wie geht die Ganzzahldivision von {x} durch {n} mit Abrundung?",
         f"Ich brauche den ganzzahligen, nach unten gerundeten Quotienten aus {x} und {n}."),
        (f"Bei {x} geteilt durch {n} interessiert mich nur der Rest.",f"Ermittle {x} modulo {n}.",
         f"Was schreibe ich für den Rest von {x} bei Teilung durch {n}?",
         f"Ich will den Divisionsrest für {x} als Dividend und {n} als Divisor."),
        (f"Die Variable {x} soll auf Werte über {n} geprüft werden.",f"Vergleiche, ob {x} echt größer ist als {n}.",
         f"Wie teste ich, ob {x} die Grenze {n} überschreitet?",f"Ich brauche eine Bedingung für {x} strikt größer als {n}."),
        (f"Die Variable {x} soll auf Werte unter {n} geprüft werden.",f"Vergleiche, ob {x} echt kleiner ist als {n}.",
         f"Wie teste ich, ob {x} die Grenze {n} unterschreitet?",f"Ich brauche eine Bedingung für {x} strikt kleiner als {n}."),
        (f"Aus der Liste {x} wird das Element mit dem Index {n} benötigt.",f"Hol den Wert am Index {n} der Liste {x}.",
         f"Wie lese ich die Liste {x} an der Indexposition {n} aus?",f"Ich will auf Index {n} von {x} zugreifen."),
    )[j]


def examples():
    # Identical slot and operation schedules across all five groups.
    old_answers={c.answer for c in p.panel()}
    for j,op in enumerate(p.OPS):
        for style in range(4):
            i=(4*j+style)%16
            n=1+(i+4*(j//4))%9
            numbers=[v for v in sorted(p.RESERVED_NUMBERS)
                     if p.Program("","", "",p.NAMES[i],op,v).answer not in old_answers]
            number=numbers[(j*4+style)%len(numbers)]
            for g,word in zip(GROUPS,[p.NAMES[i],p.NAMES[i],SHORT[i],LONG[i],COMBINED[i]],strict=True):
                value=number if g=="number" else n
                text=bodies(j,word,value)[style]
                for hint,ending in HINTS.items():
                    yield p.Program(f"{g}-{j}-{style}-{hint}",
                        f"Schreibe einen Python-Ausdruck. {text} {ending}",g,word,op,value)


def cases():
    rows=list(examples())
    if (p.fingerprint(rows)!=PANEL or len({c.prompt for c in rows})!=320 or
            len({c.answer for c in rows})!=160):
        raise ValueError("unexpected question or answer set")
    return rows


def check_training(data):
    questions,answers=set(),set()
    for c in data:
        questions.add(c.prompt)
        answers.add(c.answer)
    if any(c.prompt in questions or c.answer in answers for c in cases()):
        raise ValueError("overlap with reserved programming prompts or outputs")


def report(run):
    if (run["panel"]!=PANEL or min(run["elapsed_s"],run["peak_rss_kib"])<=0 or
            run["model"]==engines.GGUF and run["sha256"]!=engines.SHA or
            run["model"]=="crossed-e18" and run["sha256"]!=CANDIDATE):
        raise ValueError("unexpected panel, cost or checkpoint")
    totals={k:Counter() for k in (*GROUPS,"all")}
    previous=None
    for c,r in zip(cases(),run["records"],strict=True):
        if r["prompt_tokens"]<1:
            raise ValueError("missing prompt tokens")
        grade=p.grade(c,r)
        if c.key.endswith("-brief"):
            previous=c,r,grade
            continue
        a,raw,other=previous
        if a.answer!=c.answer:
            raise ValueError("answer pair mismatch")
        for group in (c.group,"all"):
            counts=totals[group]
            counts.update(pairs=1,brief=other["correct"],clear=grade["correct"],
                both=other["correct"] and grade["correct"],same=(raw["text"],raw["stop"])==(r["text"],r["stop"]),
                wrapped_brief=other["format_only"],wrapped_clear=grade["format_only"],
                limit=grade["length"]+other["length"],invalid=grade["invalid"]+other["invalid"])
    print(run["model"],run["sha256"][:12],"s/KiB",run["elapsed_s"],run["peak_rss_kib"])
    fields="pairs brief clear both same wrapped_brief wrapped_clear limit invalid".split()
    print("group",*fields)
    for k,v in totals.items():
        print(k,*(v[f] for f in fields))
    return totals


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path)
    opt=cli.add_mutually_exclusive_group()
    opt.add_argument("--root",type=Path)
    opt.add_argument("--checkpoint",type=Path)
    cli.add_argument("--binary",type=Path,default=Path("target/release/examples/neural_dialog"))
    cli.add_argument("--label",default="crossed-e18")
    cli.add_argument("--port",default=18973,type=int)
    cli.set_defaults(plain=False,device=None)
    args=cli.parse_args()
    if not (args.checkpoint or args.root):
        report(json.loads(gzip.decompress(args.archive.read_bytes())))
        return
    if args.archive.exists():
        cli.error("use a new archive path")
    maker=engines.reference if args.root else engines.direct
    run=maker(args,cases())
    run["panel"]=PANEL
    report(run)
    with args.archive.open("xb") as f:
        f.write(gzip.compress(json.dumps(run,ensure_ascii=False,separators=(",",":")).encode(),mtime=0))


if __name__=="__main__":
    main()
