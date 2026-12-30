# Welche Position zählt nach 15 anderen Entscheidungen?

**Ein einziges Zeichen am Anfang kann eine Regel über 16 Antworten
wirksam halten.** Bei zwei Takten pro Zeichen und vier Übungsfragen
erfüllen drei wachsende Graphen alle 216 paarweisen Prüfungen einschließlich
der 15 Zwischenaufgaben. Geübt wurden nur unterschiedliche Buchstaben.
Das Ergebnis auf den Starts 16530–16532 ist ein Pilot. Der
[unabhängige Prüfplan](dialog-words-standing-rule-check-protocol.md)
legt die nächsten Kriterien fest.

## Woraus lässt sich die Regel ableiten?

Angeregt durch [Miller, Erickson und Desimone](https://pubmed.ncbi.nlm.nih.gov/8756444/)
prüfen wir, ob ein früher Hinweis während weiterer Entscheidungen
nutzbar bleibt. Unsere künstlichen Aufgaben unterscheiden sich von
dem dort untersuchten visuellen Arbeitsgedächtnis. In diesem
verkürzten Beispiel sind die ersten drei korrekten Ausgaben identisch.

| Eingabe links | Ausgabe links | Eingabe rechts | Ausgabe rechts |
|---|---|---|---|
| `1AA?` | `A.` | `2AA?` | `A.` |
| `BB?` | `B.` | `BB?` | `B.` |
| `CC?` | `C.` | `CC?` | `C.` |
| `FA?` | `F.` | `FA?` | `A.` |

Im Test bildet jede Antwort selbst die nächsten beiden Eingabeereignisse.
Bei vollständig richtigen Durchgängen unterscheidet sich bis zur
letzten Entscheidung genau der erste Reiz. Ein Wiederholen der letzten
Antwort kann den Test nicht lösen. Pro Start gibt es sechs zyklische
Vorgeschichten und zwölf untrainierte Zweierfolgen. Ein zweiter Test
enthält 144 Paare zu je 16 aufeinanderfolgenden Entscheidungen zwischen
verschiedenen Zeichen, ebenfalls ausschließlich mit den zwölf neuen
Kombinationen. Alle Buchstaben sind bekannt.

## Durchgehend richtige Paare

Die ersten drei Zahlenspalten zählen vollständige Paare mit 15
neutralen Aufgaben, jeweils von 216. Die letzten drei zählen die
Folgen wechselnder Entscheidungen, jeweils von 432. Die Zahl im
Tabellenkopf gibt an, nach wie vielen Aufgaben das Training eine
neue Anweisung in einem frischen Netz beginnt. Alle hier aufgeführten
Läufe verwenden nur unterschiedliche Buchstaben im Training.

| Konfiguration | Neutral 1 | Neutral 4 | Neutral 12 | Wechselnd 1 | Wechselnd 4 | Wechselnd 12 |
|---|---:|---:|---:|---:|---:|---:|
| Zwei Takte, −1 | 0 | 216 | 216 | 0 | 432 | 432 |
| Zwei Takte, −1, Oja und Wachstum | 0 | 216 | 216 | 0 | 432 | 432 |
| Zwei Takte, −4 | 0 | 216 | 211 | 0 | 420 | 331 |
| Ein Takt, −4 und langsamer Zustand | 0 | 63 | 62 | 0 | 39 | 6 |
| Ein Takt, −10 | 0 | 0 | 0 | 0 | 0 | 0 |

Die negativen Zahlen sind Anfangswerte des rekurrenten Koeffizienten
der Zellaktualisierung. Bei zwei Takten pro Reiz folgt vor der
Antwort ein zusätzlicher Takt, bei einem Takt folgen zwei.
Die zweite Hälfte des Versuchs ersetzt ein Viertel der Paare durch
gleiche Zeichen. Bei der langsamen Variante mit vier Aufgaben steigen
die neutralen Erfolge auf 182, die wechselnden lediglich auf 40.
Beide Arten der Prüfung sind deshalb nötig.

Das Ergebnis betrifft ein Bit Entscheidungskontext. Es lässt offen,
ob die Regel durch eine neue Angabe korrigierbar ist, welche Zellen
sie tragen und wie viele unabhängige Anweisungen bestehen können.

## Kosten und Daten

90 Graphen. Jeder beginnt mit 54 Neuronen und 945 Synapsen.
2.160 Updates zu 24 Aufgaben, 259.200 Übergänge, 103.680 Zielzeichen.
Bei der Einzelübung gleicht eine neue Anweisung den zusätzlichen
Übergang der anderen Bedingungen aus. Training 782,73 CPU-s,
Einzelabfragen und Einfrieren 3,36 CPU-s, freie Verläufe 64,49 CPU-s.
Maximaler RSS pro Prozess 219.992 KiB.

~~~sh
cd docs/benchmarks
python3 -B tools/dialog_word_standing_rule.py dialog-words/standing-rule.json.gz
python3 -B -m unittest discover -s tools -p 'test_dialog_word_standing_rule.py'
~~~

[Programm](tools/dialog_word_standing_rule.py) · [Daten](dialog-words/standing-rule.json.gz)
