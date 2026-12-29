# Drei deutsche Aufgabenformen während derselben Ausbildung

Lässt sich eine erlernte Variablenschreibweise auf unterschiedlich
formulierte Aufgaben übertragen? In der [einfachsten Form](dialog-identifier-distance.md)
steht der zweibuchstabige Name ganz am Ende (A). Die zweite Form
schließt mit einem Punkt nach dem Namen (B). Die dritte verwendet
die ursprünglichen deutschen Aufforderungen zur Berechnung (C).

In diesem Entwicklungsversuch gelingt nach dem Training **kein einziges
der 256 Paare in Form C in beiden Schreibweisen**. Ein Paar verlangt
zwei korrekte Python-Ausdrücke zur gleichen Rechnung, einmal mit
einem unbekannten Namen und einmal mit den Buchstaben in umgekehrter
Reihenfolge. Der Test wertet direkt generierten Text über seine
Syntaxstruktur aus. Er führt ihn nicht aus.

| Plan | A /512 | B /512 | C /512 | A und B /512 | A, B und C /512 | Früher Name /512 | Mittlere Position /512 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A, B, C in sechs Epochen je Block | 0 | 4 | 12 | 0 | 0 | 4 | 9 |
| Umgekehrte Blöcke | 238 | 6 | 0 | 3 | 0 | 0 | 0 |
| A, B, C jeweils eine Epoche im Wechsel | 28 | 55 | 7 | 7 | 0 | 0 | 7 |
| Sechs A, dann B und C im Wechsel | 20 | 92 | 9 | 8 | 1 | 2 | 34 |
| Drei A, drei B, dann vier Folgen C, A, B, C | 21 | 40 | 9 | 11 | 2 | 16 | 20 |
| Alle drei Formen in jeder Epoche | 137 | 161 | 16 | 46 | 3 | 7 | 15 |
| Alle drei mit einem Takt und einer Pause | 73 | 112 | 12 | 31 | 3 | 0 | 0 |

Die Spalten für mehrere Formen fordern für denselben Namen und dieselbe
Operation Erfolg bei jeder genannten Form. In der vorletzten Zeile sind
unter den 46 gemeinsamen Treffern alle acht Operationen für genau
einen Namen enthalten. In jeder Zeile bleiben
0/256 Paare über A und B gemeinsam vollständig.

## Lernen und Verlernen

Nach den ersten sechs A-Epochen gelingen 299 Beispiele in A,
darunter 92 beidseitige Paare. Nach sechs weiteren B-Epochen sind
es in A nur noch 16, dafür 214 in B. Nach dem C-Block bleiben davon
0 und 4. In der umgekehrten Abfolge erzielt das Netz am Ende 238 in A,
aber keine richtige Lösung in C. Dort sind 493 Operationen und 481
Zahlen richtig, während der Name in 447 Antworten auf einen der
beiden Buchstaben verkürzt ist. Die Werte hängen stark von der
letzten Übung und der Position der Reize ab.

## Vergleich und Kosten

Ein Entwicklungsstart 16464 auf der RTX 3060. Je Form sehen
2.688 von 8.064 Zeilen unterschiedlich aus. Die restlichen 5.376
liefern die gemeinsamen BPE-Regeln für 514 direkte Ports je Seite.
Jedes Beispiel erscheint in jeder Form genau sechsmal, die Lösung
bleibt identisch. Bei der gleichzeitigen Übung rotieren Drittel
des Datensatzes über die Formen. Alle Varianten durchlaufen 4.536
Updates à 32 Beispiele mit 6.008.088 Übergängen und 963.486
beaufsichtigten Zielen. Die ersten sechs verwenden zwei Takte je Token.
Die letzte spart Takte, sie ist keine Kontrolle mit identischem
Rechenaufwand. Dreiphasige Entwicklung bis 1.220 Neuronen und 47.620
Synapsen in allen sieben Graphen.

Training zusammen 2.587,23 s Laufzeit und 2.429,96 CPU-s. Höchster RSS
eines Trainingsprozesses 398.688 KiB. Maximal beobachteter
GPU-Prozessspeicher 554 MiB bei Abtastung alle 500 ms. Antworten aus
den Snapshots nach 6, 12, 18 Epochen und dem Endmodell zusammen
188,84 s. Die [Archive](dialog-lexicon/) enthalten die jeweilige
Trainingskurve, Prüfsummen, Zeiten und Antworten.

~~~sh
p=docs/benchmarks/tools/dialog_identifier_spacing.py
for f in docs/benchmarks/dialog-lexicon/spacing-*.json.gz
do
  python3 -B "$p" "$f"
done
cargo build --locked --release --example neural_dialog --features checkpoint,cuda
root=$(mktemp -d)
for arm in staged reverse mixed interval review simultaneous
do
  python3 -B "$p" "$root/$arm.json.gz" --train "$root/$arm" --arm "$arm"
done
python3 -B "$p" "$root/short.json.gz" --train "$root/short" --arm simultaneous --ticks 1 --response-wait 1
~~~
