# Hilft wechselnde Satzfolge auch bei einer neuen Formulierung?

Im [Kontrolltest bei gleicher Länge](dialog-assistant-wording.md)
scheitern beide untersuchten Graphen häufig nach einem Tausch von
Anweisung und Inhalt. In einer [Lernstudie von Gómez](https://pubmed.ncbi.nlm.nih.gov/12219809/)
variierte die Vielfalt der mittleren Elemente künstlicher Folgen.
Unter hoher Vielfalt erkannten die Teilnehmenden eine nicht direkt
benachbarte Abhängigkeit. Wir übernehmen daraus die Frage, ob
veränderliche Oberflächenformen die gemeinsame Funktion leichter
erlernbar machen. Die Position ganzer Satzteile und die NERVA-Aufgaben
sind ein eigener Modellversuch.

## Vor dem Training

`all` ist der eingefrorene [Bezugswert](dialog-assistant-joint.md)
mit Startwert 17034. Die neuen Graphen lernen von Beginn an mit
denselben drei Phasen, Sequenzlängen, Gewichten zu Beginn,
Paketen und Zielen in derselben Reihenfolge. Die Änderung betrifft
allein die Reihenfolge der beiden Satzteile in ausgewählten Übungen.

* `simple` vertauscht in 192 Fragen zur Wortauswahl und 384 Fragen
  nach einfachen Ausdrücken die zwei Satzteile. Ganze Vierergruppen
  bleiben zusammen. Jeder betroffene Inhalt wird weiterhin nur
  einmal pro Epoche präsentiert.
* `extended` verändert zusätzlich 384 Fragen nach Ausdrücken mit
  zusammengesetzten Namen. Auch hier bleiben die Operation, der Name
  und die Antwort unverändert.

Der Tokenizer muss dieselbe Tabelle einschließlich der Zahl der
Eingabe- und Zielreize bilden. Pro veränderter Zeile bleibt die
Häufigkeit jedes Tokens gleich. Wörter, Zahlen, Operationen und
Vergleichsgruppen aus dem Prüfteil bleiben ausgeschlossen, soweit
es die [ursprüngliche Aufteilung](dialog-assistant-transfer-protocol.md)
vorsieht. Für den bekannten Übungsausschnitt `seen` prüfen wir weiter
die ursprünglichen Fragen. Einige davon werden nun anders geübt.

## Ziele am Ende von 24 Epochen

1. Primär soll `simple` beim Wort und beim einfachen Ausdruck jeweils
   mindestens 48 von 96 Aufgaben in **allen vier Formen** lösen. Die
   vertraute Ausgangsform darf höchstens zehn Treffer je Bereich
   verlieren. Die geänderte Folge mit einem anderen Wort kommt im
   Training dieser Aufgabe nicht vor.
2. Um die Übertragung zu prüfen, zählen wir die vierfach gelösten
   Ausdrücke mit zusammengesetzten Namen. Wir berichten, ob `simple`
   ohne geänderte Übungen dieser Art 24 von 96 erreicht. Ebenso, ob
   `extended` mindestens 24 mehr als `simple` löst.
3. Zusätzliche Transferprüfung auf je 96 bisher nicht getesteten
   Fragen und ihrer Umstellung. Bei den Wörtern lautet die Bitte
   „Gib nur das erste Wort zurück.“ bzw. „Gib nur das zweite Wort
   zurück.“ Beim Code „Gib nur den Ausdruck in Python aus.“. Die
   Inhalte entsprechen den 96 Aufgaben des betreffenden Bereichs.
   Wir fordern für `simple` beim Wort und beim einfachen Ausdruck
   jeweils mindestens 48 in **beiden** Anordnungen und jeweils 24
   mehr als bei `all`. Diese Auswertung wurde vor der ersten
   Messung der drei Graphen auf den neuen Formulierungen festgelegt.

Wir berichten unverändert auch alle fünf früheren Messreihen und
die allgemeine Kontrollprüfung. Jeder Plan verwendet vorerst einen
Startwert. Der Vergleich dient der Auswahl für eine Wiederholung.

## Umsetzung und wiederholter Ausgangswert

Die Vorprüfung der drei Dateien bestätigt die identischen
Tokenhäufigkeiten in jeder geänderten Frage einschließlich der
beiden Satzzeichen. Die Änderungen betreffen bei den Wortpaaren die
geraden Abstände der beiden Begriffe im ursprünglichen Bestand.
Für die einfachen Ausdrücke verwenden wir bei der Aufgabenverteilung
`(n − 1 − g) mod 3 = 1`. Dabei bezeichnet `n` die Zahl und `g`
die Gruppe der beiden Variablen. In jeder betroffenen Vorlage
wechseln alle vier Zeilen gemeinsam.

Der [erneute Ausgangslauf](dialog-assistant/variation-all-17034.json.gz)
reproduziert die Werte aller vier Varianten mit den zwei bekannten
Wortlauten. Bei den zusätzlichen, bisher ungeprüften Sätzen löst
`all` in beiden Anordnungen zusammen **0 von 96** je Bereich.
Die Einzelwerte in ursprünglicher und umgekehrter Anordnung sind
32 und 0 bei Wortwahl, 1 und 1 bei Ausdrücken und 2 und 0 bei
zusammengesetzten Namen. Bei den einfachen Ausdrücken sind die
beiden Treffer verschiedene Fragen. Messzeiten der Wiederholung
8,200 s und 5,715 s auf der geteilten GPU, zusammen 12,750
CPU-Sekunden. Höchster Prozessspeicher 307.788 KiB.

~~~sh
d=docs/benchmarks
engine=target/release/examples/neural_dialog
python3 -B "$d/tools/dialog_assistant_variation.py" \
  "$d/dialog-assistant/variation-all-17034.json.gz" --data "$GERMANQUAD"
for arm in simple extended
do
  python3 -B "$d/tools/dialog_assistant_variation.py" \
    "variation-$arm-17034.json.gz" --data "$GERMANQUAD" \
    --binary "$engine" --arm "$arm" --train "$arm-17034"
done
~~~

[Programm](tools/dialog_assistant_variation.py) · [Testfälle](tools/test_dialog_assistant_variation.py)
