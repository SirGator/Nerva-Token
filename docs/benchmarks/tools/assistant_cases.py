"""Independent German instruction set. Keep this module out of all training pipelines."""
from dataclasses import dataclass
import hashlib
import json


@dataclass(frozen=True)
class Case:
    group: str
    prompt: str
    answer: object = None
    kind: str = "text"

    @property
    def key(self):
        return self.group + "-" + hashlib.sha256(self.prompt.encode()).hexdigest()[:12]

    @property
    def limit(self):
        return 256 if self.kind == "open" else 96


def questions():
    for prompt, answer in [
        ("Schreibe nur das zweite Wort aus dem Satz: Der rote Kran steht still.", "rote"),
        ("Nur in Kleinbuchstaben, ohne Punkt: NORDTOR", "nordtor"),
        ("Kehr die Reihenfolge der Wörter um. Behalte die Schreibweise jedes Wortes bei. Sonst nichts. Heute ist Freitag", "Freitag ist Heute"),
        ("Gib die Initialen von Ada Marie Klein ohne Trennzeichen in Großbuchstaben aus.", "AMK"),
        ("Verbessere nur den Tippfehler. Antworte mit dem ganzen Satz. Die Tasse ist leeer.", "Die Tasse ist leer."),
        ("Ersetze in 'rot rot grün' nur das erste 'rot' durch 'blau'. Antworte ohne Anführungszeichen.", "blau rot grün"),
        ("Entferne alle Leerzeichen aus der folgenden Zeile und gib nur das Ergebnis aus.\nA 9 z 4 B", "A9z4B"),
        ("Gib von Rad, Hut, Buch das längste Wort aus. Nur das Wort.", "Buch"),
        ("Welche Farbe kommt zweimal vor? Nur die Farbe.\nrosa, gelb, grau, gelb, rot", "gelb"),
        ("Wiederhole den Text zwischen den Klammern exakt, ohne Klammern. (Tag-17_Öl!)", "Tag-17_Öl!"),
    ]:
        yield Case("text", prompt, answer)

    for raw, answer in [
        ('Miro hat 4 Hefte. Felder "name" und "anzahl" als Text und ganze Zahl.', {"name": "Miro", "anzahl": 4}),
        ('Ticket L-72 ist noch offen. Felder "ticket" als Text und "erledigt" als Boolean.', {"ticket":"L-72","erledigt":False}),
        ("Die geraden Zahlen aus 3, 10, 4, 7, 0 in der Eingabereihenfolge als Array von Zahlen.", [10,4,0]),
        ("Die eindeutigen Einträge aus Birne, Apfel, Birne, Kiwi alphabetisch als Array von Strings.", ["Apfel","Birne","Kiwi"]),
        ('Der Zug nach Bern fährt um 08:04. Textfelder "zeit" im Format HH:MM und "ziel".', {"zeit":"08:04","ziel":"Bern"}),
        ('Aus "Jana,34\\nPeter,19" eine Liste in dieser Reihenfolge. Jeder Eintrag hat "name" als Text und "alter" als Zahl.',
         [{"name":"Jana","alter":34},{"name":"Peter","alter":19}]),
        ('Paket 709 enthält Tee. Gib nur die Felder "id" (Zahl) und "preis" (Zahl oder null bei fehlender Angabe) an.', {"id":709,"preis":None}),
        ('Aus 4 Äpfeln, 2 Birnen und 3 Äpfeln die Summen pro Sorte unter den Schlüsseln "Apfel" und "Birne".', {"Apfel":7,"Birne":2}),
        ("Die Namen der aktiven Nutzer als Array, in der Reihenfolge der Tabelle.\nName;aktiv\nKim;0\nOli;1\nIna;1", ["Oli","Ina"]),
        ('Wandle dies in gültiges JSON um. Behalte die Werte und Datentypen bei.\n{\'text\': \'blau\', \'ok\': True, \'reste\': None}',
         {"text":"blau","ok":True,"reste":None}),
    ]:
        yield Case("daten", "Antworte ausschließlich mit gültigem JSON ohne Markdown. " + raw, answer, "json")

    # Each pair changes just one relevant fact while holding the rest of the prompt constant.
    log = " ".join(
        f"Eintrag {n} vermerkt eine Lieferung von {n+13} leeren Fächern an Lager {n%6+3}."
        for n in range(1, 21)
    )
    for template, variants in [
        ("Nora nimmt den {} Bus. Ali nimmt den gelben Bus. Beide kommen an. Welche Farbe hat Noras Bus? Nur die Farbe in der Grundform.",
         [("roten","rot"),("blauen","blau")]),
        ("Zuerst war Treffpunkt Hafen. Korrektur: Wir treffen uns am {}. Der Bus hält auch am Hafen. Wo treffen wir uns jetzt? Antworte mit dem Ortsnamen ohne Artikel.",
         [("Markt","Markt"),("Turm","Turm")]),
        ("Marke A gehört Kim. Marke B gehört Jan. Pia hat C. {} tauscht mit Pia die Marke. Wer hat danach A? Nur der Vorname.",
         [("Kim","Pia"),("Jan","Kim")]),
        ("Für Lin gilt: Eintritt {}. Für Kai ist der Eintritt frei. Wie viel muss Lin zahlen? Nur die Zahl oder UNBEKANNT, wenn es im Text fehlt.",
         [("7 Euro","7"),("erst nach zehn Uhr","UNBEKANNT")]),
        ("Im Archiv trägt Kiste Elm den Kennbuchstaben {}. " + log + " Kiste Ulm hat den Buchstaben V. Welchen Kennbuchstaben hat Elm? Gib nur den Buchstaben aus.",
         [("T","T"),("H","H")]),
    ]:
        for clue, target in variants:
            yield Case("kontext", template.format(clue), target)

    for prompt, answer in [
        ("Vier Kisten enthalten je sieben Messer. Fünf Messer fehlen jetzt. Wie viele sind noch da? Nur die Zahl.", "23"),
        ("Der Bus startet um 23:48 und fährt 37 Minuten. Gib nur die Ankunftszeit im Format HH:MM aus.", "00:25"),
        ("Welches ist die kleinste ganze Zahl zwischen 20 und 50, die durch 6 und 4 teilbar ist? Nur die Zahl.", "24"),
        ("A ist schwerer als B, C ist leichter als B. Sortiere absteigend nach Gewicht. Nur die drei Buchstaben ohne Leerzeichen.", "ABC"),
        ("Im Regal steht Rot direkt links von Blau. Grün steht links von Rot. Welches Buch steht in der Mitte? Antworte mit einem der drei Farbnamen.", "Rot"),
        ("Alle Kraniche sind Vögel. Einige Vögel ziehen im Winter fort. Folgt zwingend, dass jeder Kranich fortzieht? Nur ja oder nein.", "nein"),
        ("Eine von drei Kugeln ist schwerer als die anderen beiden. Wie viele Wägungen mit einer Balkenwaage genügen im schlimmsten Fall mindestens? Nur die Zahl.", "1"),
        ("A und B haben zusammen 20 Marken. A hat vier mehr als B. Wie viele hat B? Nur die Zahl.", "8"),
        ("Ein Heft kostet 180 Cent. Nach einer Preissenkung um 15 Prozent kostet es wie viele Cent? Nur die Zahl.", "153"),
        ("Auf einer Bank sitzen drei Kinder. Zwei davon haben je einen grünen Ball. Wie heißt das dritte Kind? Antworte nur mit dem Namen oder UNBEKANNT, falls er fehlt.", "UNBEKANNT"),
    ]:
        yield Case("logik", prompt, answer)

    for code, output in [
        ("print(8 // 3 + 2 ** 3)", "10"),
        ('print("Banane"[1::2])', "aae"),
        ("z = [1, 2]\nw = z\nw.append(3)\nprint(len(z))", "3"),
        ("print(sum(i for i in range(8) if i % 3 == 1))", "12"),
        ("xs = [3, 1, 3, 7]\nprint(len(set(xs)))", "3"),
        ('print({"x": 0}.get("x", 9))', "0"),
        ("n = 2\nfor x in [3, 4]:\n    n = 2 * n - x\nprint(n)", "-2"),
        ('print("-".join(sorted(["Eis", "Bad", "Zoo"])))', "Bad-Eis-Zoo"),
        ("def f(x, seen=[]):\n    seen.append(x)\n    return len(seen)\nf(8)\nprint(f(5))", "2"),
        ("print(bool('0') and not bool([]))", "True"),
    ]:
        yield Case("python", "Was gibt dieser Python-3-Code aus? Nur die Ausgabe ohne Markdown.\n" + code, output)

    ints = (-29, -8, -1, 0, 1, 2, 9, 180)
    seqs = ([5, 1, 7], [9], [-2, -2, 3, 0], [1, 1, 1, 1], [6, -7, 11, 0, -5])
    strings = ("", "T", "Eine Welt", "abba", "  Lok  ", "Bär_3")
    for request, domain, fn in [
        ("die ganze Zahl x verdreifacht und danach 2 addiert", ints, lambda x: 3*x+2),
        ("für eine ganze Zahl x prüft, ob sie gerade ist (bool)", ints, lambda x: x % 2 == 0),
        ("die ganze Zahl x auf das geschlossene Intervall von 0 bis 10 begrenzt", ints, lambda x: min(10,max(0,x))),
        ("die Differenz zwischen Maximum und Minimum der nichtleeren Liste x aus ganzen Zahlen berechnet", seqs, lambda x: max(x)-min(x)),
        ("den letzten Eintrag der nichtleeren Liste x liefert", seqs, lambda x: x[-1]),
        ("die Summe aller Einträge außer dem ersten der nichtleeren Liste x berechnet", seqs, lambda x: sum(x[1:])),
        ("eine aufsteigend sortierte Kopie der Zahlenliste x liefert", seqs, sorted),
        ("die Zeichen des Strings x in umgekehrter Reihenfolge ausgibt", strings, lambda x: x[::-1]),
        ("alle Leerzeichen am Anfang und Ende des Strings x entfernt und den Rest in Kleinbuchstaben umwandelt", strings, lambda x: x.strip().lower()),
        ("für einen String x prüft, ob er vorwärts und rückwärts identisch ist (bool)", strings, lambda x: x == x[::-1]),
    ]:
        yield Case("code", "Schreibe nur einen Python-Ausdruck ohne Markdown, der " + request +
                   ". Die Variable x existiert. Erlaubt sind Literale, Arithmetik ohne Potenzen, Vergleiche, "
                   "Index, Slices, min, max, abs, len, sum, sorted und die Methoden strip, lower, upper.",
                   [(x,fn(x)) for x in domain], "expression")

    for prompt in (
        "Formuliere eine kurze höfliche E-Mail an Frau Roth. Verschiebe unseren Termin von Dienstag um 9 Uhr auf Donnerstag um 14 Uhr und bitte um Bestätigung.",
        "Erkläre einem Kind in höchstens drei Sätzen, warum nasse Wäsche im Wind schneller trocknet.",
        "Fasse in einem Satz zusammen und nenne das wichtigste Risiko. Wir haben 20 Räder. 14 sind repariert. 6 warten auf Ersatzteile. Die Tour morgen braucht 18.",
        "Schreibe eine Python-Funktion, die in einer Liste von Strings Duplikate entfernt und die erste Reihenfolge beibehält. Ergänze zwei Tests.",
        "Bei einer API sinkt die mittlere Antwortzeit, aber das 99. Perzentil steigt. Wie kann das passieren und was würdest du als Erstes untersuchen?",
        "Ich möchte meine eigene App für ein Treffen live vorführen und habe noch zwei Stunden. Was sollte ich priorisieren? Stelle eine Rückfrage zu meiner Situation.",
    ):
        yield Case("frei", prompt, kind="open")


CASES = tuple(questions())


def fingerprint():
    raw = json.dumps([vars(c) for c in CASES], sort_keys=True, ensure_ascii=False, separators=(",",":"))
    return hashlib.sha256(raw.encode()).hexdigest()
