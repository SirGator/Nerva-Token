# Programmieraufträge im laufenden Netz

Bei zwei gemeinsam geübten Aufträgen löst NERVA in Runde eins 1.087
und in Runde acht 1.085 von 3.072 Aufgaben. **698 Aufgaben** gelingen
unabhängig von ihrer Position in allen acht Runden. Nur ein Gespräch
von 3.072 besteht aus acht durchgehend korrekten Antworten.

Der [vorab festgelegte Hauptvergleich](dialog-identifier-conversations-protocol.md)
verfehlt das Ziel. Vier gemeinsam geübte Aufträge bringen in Runde acht
852 zusätzliche Treffer, kosten aber in der ersten Runde 250. Zulässig
waren höchstens 154 verlorene bei mindestens 308 zusätzlichen Treffern.
Die Ergebnisse für zwei und acht Aufträge sind explorativ.

## Was stabil bleibt

Start 16464, jeweils 514 direkt zugeordnete Eingabe- und Ausgabeneuronen.
Jede Spalte des Tests enthält dieselben Aufgaben in anderer Reihenfolge.
Ein Gespräch enthält acht verschiedene Aufgaben. Für jede neue Aufgabe
gibt das Netz seinen eigenen Ausdruck aus. Der Prüfer vergleicht den
Syntaxbaum mit der Vorgabe, ohne Code auszuführen. Er greift weder in
die Ausgabe noch in die neuronalen Zustände ein.

| Gemeinsam geübt | Runde 1 | Runde 2 | Runde 4 | Runde 8 | Dieselbe Aufgabe in allen Positionen | Nie richtig | Vollständige Gespräche |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.176 | 0 | 0 | 0 | 0 | 1.896 | 0 |
| 2 | 1.087 | 1.083 | 1.079 | 1.085 | 698 | 1.661 | 1 |
| 4 | 926 | 785 | 846 | 852 | 398 | 1.851 | 0 |
| 8 | 22 | 29 | 39 | 47 | 1 | 2.949 | 0 |

Beim Zweiertraining gehen in Runde acht 157 anfängliche Treffer
verloren und 155 andere Aufgaben gelingen neu. Beim Einzeltraining
erreichen in Runde acht 2.034 Antworten die Längengrenze von 32 Tokens,
beim Zweiertraining keine. Das Modell aus dem Einzeltraining hat
dieselbe Prüfsumme und dieselben Einzelantworten wie der frühere
[gemischte Lauf](dialog-identifier-endings.md).

| Aufgaben beim Zweiertraining | In allen Positionen richtig | Anzahl |
|---|---:|---:|
| Umformulierte Anweisung | 166 | 256 |
| Name ganz am Ende | 162 | 512 |
| Andere Reihenfolge | 151 | 256 |
| Neue Kombination | 114 | 256 |
| Später Name vor Punkt | 76 | 512 |
| Weitere neue Aufgaben | 20 | 256 |
| Zahlen | 9 | 256 |
| Ungeübte Variablennamen | 0 | 256 |
| Buchstabenpaare in der ursprünglichen Form | 0 | 512 |

Jede Aufgabe liefert alle benötigten Angaben. Die Messung belegt hier
eine bessere Neuausrichtung auf die nächste Frage. Ob das Netz eine
frühere Regel behält, prüfen wir [getrennt](dialog-words-rule-check.md).
Die große Lernlücke bei acht verbundenen Aufträgen ist bereits im
Trainingsverlust sichtbar. Die Ursache bleibt offen.

## Aufwand und Kontrolle

Je 18 Epochen mit denselben 145.152 Aufträgen, 4.536 Updates und
963.486 Zielereignissen. 1.220 Neuronen und 47.620 Synapsen am Ende.
Verbundene Beispiele erhöhen die Zahl der Übergänge ohne zusätzliches
Lernziel. Die Zahl der unabhängigen Verläufe pro Batch von 32 sinkt.
Die Zeiten hängen von der Auslastung des gemeinsam genutzten Rechners ab.

| Gemeinsam | Übergänge | Letzter Trainingsverlust | Training s | CPU s | Spitze KiB | GPU-Stichprobe MiB | Prüfungen s / CPU s / KiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 6.109.254 | 0,147 | 315,4 | 314,3 | 385.632 | 330 | 94,4 / 94,1 / 300.840 |
| 2 | 6.181.830 | 0,191 | 532,9 | 531,0 | 386.068 | 298 | 77,1 / 76,8 / 299.608 |
| 4 | 6.218.118 | 0,333 | 570,1 | 568,4 | 385.832 | 266 | 76,5 / 76,3 / 299.596 |
| 8 | 6.236.262 | 1,262 | 665,3 | 658,6 | 386.428 | 234 | 94,5 / 94,2 / 299.848 |

Die [gespeicherten Ausgaben](dialog-lexicon/) sind ohne GPU prüfbar.
Das Programm verifiziert unter anderem Trainingsbudgets, Fragen,
Prüfsummen und die Übereinstimmung der ersten Antwort mit dem Einzeltest.

~~~sh
python3 -B docs/benchmarks/tools/dialog_identifier_conversations.py \
  docs/benchmarks/dialog-lexicon/conversations-?-16464.json.gz
~~~

Der [Folgeversuch](dialog-identifier-cycles-protocol.md) mischt einzelne
und verbundene Aufträge. Ein einzelner häufig verwendeter Start reicht
für eine Entscheidung über das Trainingsverfahren noch nicht aus.
