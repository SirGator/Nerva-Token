"""Independent variation of wording, sentence order and requested Python operation."""
from collections import Counter
from dataclasses import replace
from itertools import islice

import dialog_programs as p

# These are training pairs. The fourth formulation of p.requests remains
# reserved for measurement, including for different operands.
INSTRUCTIONS = (
    "Gib einen Python-Ausdruck zurück.",
    "Zeige mir bitte nur den Ausdruck in Python.",
    "Nur Python, ohne Erklärung.",
    "Schreibe genau einen Ausdruck in Python.",
    "Nur der Ausdruck in Python genügt.",
    "Als Antwort bitte ausschließlich den Python-Ausdruck.",
)
VARIANTS = ("linked", "crossed")


def bodies(x, n, j):
    return (
        (f"Was muss ich schreiben, damit ich {x} um {n} erhöhe?",
         f"Wie kann ich {n} zu {x} addieren?",
         f"Was ergibt die Summe aus {x} und {n}?",
         f"Zu {x} soll noch {n} dazu.",
         f"Wie lautet der Wert von {x} plus {n}?",
         f"Ich will zu {x} die Zahl {n} addieren."),
        (f"Was muss ich schreiben, damit ich {x} um {n} verringere?",
         f"Wie kann ich {n} von {x} abziehen?",
         f"Was ergibt die Differenz aus {x} und {n}?",
         f"Von {x} soll {n} abgezogen werden.",
         f"Wie lautet der Wert von {x} minus {n}?",
         f"Ich will von {x} die Zahl {n} subtrahieren."),
        (f"Was muss ich schreiben, damit ich {x} mit {n} multipliziere?",
         f"Wie kann ich das Produkt von {x} und {n} bilden?",
         f"Was ergibt das {n}-Fache von {x}?",
         f"Ich möchte {x} mit {n} multiplizieren.",
         f"Wie lautet der Wert von {x} mal {n}?",
         f"Ich will die Zahl {n} mit {x} multiplizieren."),
        (f"Was muss ich schreiben, damit ich {x} ganzzahlig durch {n} teile?",
         f"Wie kann ich {x} durch {n} teilen und abrunden?",
         f"Was ergibt die Ganzzahldivision von {x} durch {n}?",
         f"Teile {x} durch {n} mit Abrundung.",
         f"Wie lautet der abgerundete Wert von {x} geteilt durch {n}?",
         f"Ich will den Wert von {x} ganzzahlig durch die Zahl {n} teilen."),
        (f"Was muss ich schreiben, damit ich den Rest von {x} durch {n} bekomme?",
         f"Wie kann ich {x} modulo {n} berechnen?",
         f"Was bleibt als Rest, wenn ich {x} durch {n} teile?",
         f"Ich möchte den Rest der Division von {x} durch {n}.",
         f"Wie lautet der Divisionsrest für {x} und {n}?",
         f"Ich will {x} durch die Zahl {n} teilen und nur den Rest behalten."),
        (f"Was muss ich schreiben, damit ich prüfe, ob {x} über {n} liegt?",
         f"Wie kann ich testen, ob {x} größer als {n} ist?",
         f"Ist der Wert von {x} höher als {n}?",
         f"Prüfe, ob {n} kleiner als {x} ist.",
         f"Wie lautet der Test für {x} größer als {n}?",
         f"Ich will wissen, ob {x} die Zahl {n} übersteigt."),
        (f"Was muss ich schreiben, damit ich prüfe, ob {x} unter {n} liegt?",
         f"Wie kann ich testen, ob {x} kleiner als {n} ist?",
         f"Ist der Wert von {x} niedriger als {n}?",
         f"Prüfe, ob {n} größer als {x} ist.",
         f"Wie lautet der Test für {x} kleiner als {n}?",
         f"Ich will wissen, ob {x} die Zahl {n} unterschreitet."),
        (f"Was muss ich schreiben, damit ich den Eintrag am Index {n} aus {x} auslese?",
         f"Wie kann ich auf den Eintrag mit Index {n} in {x} zugreifen?",
         f"Was steht in der Liste {x} am Index {n}?",
         f"Ich möchte aus {x} das Element am Index {n}.",
         f"Wie lautet der Zugriff auf Index {n} von {x}?",
         f"Ich will den Wert aus der Liste {x} am Index {n} lesen."),
    )[j]


def samples(variant):
    """Reuse the precise supervised answers and held pairs of the width trial."""
    if variant not in VARIANTS:
        raise ValueError("unexpected phrasing variant")
    rows = iter(p.samples(True, width=True))
    for block, first in enumerate(rows):
        batch = [first, *islice(rows,8)]
        if len(batch)!=9 or len({(r.name,r.op) for r in batch})!=1:
            raise ValueError("unexpected example order")
        j = p.OPS.index(first.op)
        for k,r in enumerate(batch):
            template, rotation = divmod(k,3)
            if rotation==template:
                yield r
                continue
            style = template*2 + (rotation-template)%3 - 1
            body = bodies(r.name,r.n,j)[style]
            # Rotate independently of the semantics of the instruction.
            # The same multiset of words, targets and punctuation occurs
            # in both files, at exactly the same total byte cost.
            shift = 0 if variant=="linked" else int(p.sha(f"style/{block}")[:8],16)%6
            hint = INSTRUCTIONS[(style+shift)%6]
            lead = style%2==0 if variant=="linked" else int(p.sha("order/"+r.key)[:8],16)%2==0
            yield replace(r,prompt=f"{hint} {body}" if lead else f"{body} {hint}")


def fresh():
    """Additional prompts with the format hint held constant across tasks."""
    for i,x in enumerate(p.NAMES):
        for n in range(1,10):
            if not p.held(i,n):
                continue
            for j,op in enumerate(p.OPS):
                text = (
                    f"Zu der Variablen {x} kommen {n} hinzu.",
                    f"Der Wert {x} soll um {n} sinken.",
                    f"Gesucht ist {x} multipliziert mit {n}.",
                    f"Ich suche den nach unten gerundeten Quotienten von {x} und {n}.",
                    f"Ich suche den Rest, der bei {x} geteilt durch {n} übrig bleibt.",
                    f"Die Bedingung soll stimmen, falls {x} mehr als {n} ist.",
                    f"Die Bedingung soll stimmen, falls {x} weniger als {n} ist.",
                    f"Aus der Folge {x} soll der Eintrag am Index {n} kommen."
                )[j]
                yield p.Program(f"fresh-{i}-{n}-{j}",text+" Einen Python-Ausdruck bitte.",
                                "fresh",x,op,n)


def corpus(variant):
    rows = list(samples(variant))
    refs = [*p.panel(),*fresh()]
    if (len(rows)!=8064 or len({r.prompt for r in rows})!=8064 or
            not {r.prompt for r in rows}.isdisjoint(r.prompt for r in [*refs,*p.CASES]) or
            not {r.answer for r in rows}.isdisjoint(r.answer for r in refs) or
            Counter(r.answer for r in rows)!=Counter(r.answer for r in p.samples(True,width=True))):
        raise ValueError("overlap, duplicate prompt or unexpected exposure")
    return "".join(f"{r.prompt}\t{r.answer}\n" for r in rows)
