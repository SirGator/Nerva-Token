# Welche Übung ermöglicht Behalten und Wechseln?

**Eine der 72 Varianten mit verschiedenen Übungsabständen löst alle
drei Tests vollständig.** Dieselbe Konfiguration mit zwei anderen
Startwerten verfehlt das Ziel deutlich. Mehrere weitere Netze lösen
die Aufgabe nach mehr Übung. Die unabhängige Prüfung folgt dem
[getrennten Prüfplan](dialog-words-rule-check-protocol.md).

## Unterschiedliche Zeitabstände

Wir behalten das [Aufgabenformat](dialog-words-changing-rule.md)
bei. Zwölf Fragen und ihre Gegenfolge bilden ein Update. Die Wörter
stehen in beiden Durchläufen an denselben Positionen. Jede Anweisung
ist im zweiten Durchlauf umgekehrt. Bei einem Viertel der Paare ist
die Antwort für beide Anweisungen gleich. Die 18 verschiedenen
Trainingspaare und sechs gleichen Paare sind gleich häufig.
Alle Trainingsdaten bleiben synthetisch.

Die erste Stufe gibt vier Anweisungen in Abständen von drei Fragen.
Später werden die Abstände variabel. Pro zehn Übungsblöcke sinkt die
Zahl der Anweisungen je Zweig von 40 über 32 und 22 auf 19. Die
Mischung ordnet dieselben 2.160 Blöcke unabhängig vom Lernstand um.
Die Tabelle zeigt, wie viele Tests auf den drei Starts 16530–16532
zusammen gelingen. In der letzten Spalte muss jede der vier
Ziffernfolgen nach 15 weiteren Aufgaben bestehen.

| Folge der Übungen | Rückwege je Eingang | Eine Regel /432 | Drei Regeln, alle acht /108 | Alle vier nach 15 /216 |
|---|---:|---:|---:|---:|
| Stufen | 0 | 365 | 0 | 0 |
| Gemischt | 0 | 201 | 0 | 3 |
| Stufen | 4 | 339 | 7 | 10 |
| Gemischt | 4 | 306 | 24 | 118 |
| Stufen | 12 | 187 | 1 | 7 |
| Gemischt | 12 | 276 | 34 | 135 |
| Stufen, stärker negativer Startwert | 4 | 144 | 36 | 77 |
| Gemischt, stärker negativer Startwert | 4 | 0 | 1 | 2 |

Das Zellgate beginnt bei `-1 8 -0.5`, in den letzten beiden Zeilen
bei `-4 8 -0.5`. Die vollständige [Messung](dialog-words/rule-spacing.json.gz)
umfasst sechs Zellkonfigurationen und vier Übungspläne.
Dazu gehören Programme ohne gleiche Buchstaben, ein durchgehend
selteneres Auftreten der Hinweise und Zellen mit einer zusätzlichen
langsamen Zustandskomponente. Keine erreicht durchgängig das Ziel.

Bei `plain-stages` entfallen alle 144 dauerhaft gelösten Paare und
alle 36 Achtergruppen auf Start 16531. Dieser Graph bewältigt außerdem
alle 72 neutralen Präfixe sowohl mit einer Anweisung als auch mit
**jeder** zweiten Anweisung bei allen fünf Abständen.
[Zellaustausch](dialog-words-rule-order.md) untersucht diesen Fall.

## Ein zweiter Durchgang und veränderte Anfangswerte

Die zweite Serie verwendet die gemischte Folge. In Durchgang zwei
werden alle Blöcke ein weiteres Mal in einer anderen Reihenfolge
präsentiert. Die Phasengrenzen liegen wieder bei einem Viertel und
der Hälfte des Laufs. Alle Zellen an den Ein- und Ausgängen starten
mit Gedächtniskoeffizient 0,3. Wir verändern den Anfangswert im
Kern. Die Spalten verwenden dieselben Definitionen wie oben.

| Anfang im Kern | Rückwege | Durchgänge | Eine Regel /432 | Alle acht /108 | Alle vier nach 15 /216 |
|---|---:|---:|---:|---:|---:|
| 0,30 | 4 | 2 | 269 | 94 | 142 |
| 0,65 | 4 | 1 | 253 | 83 | 141 |
| 0,65 | 4 | 2 | 396 | 96 | 209 |
| 0,65 | 0 | 2 | 350 | 101 | 139 |
| 0,65 | 12 | 2 | 119 | 47 | 65 |
| 0,95 | 4 | 2 | 216 | 62 | 103 |
| 0,30 und feste Struktur | 12 | 2 | 403 | 92 | 212 |

Die Kontrolle mit fester Struktur deaktiviert auch Oja. In der
[zweiten Serie](dialog-words/rule-retention.json.gz) erreichen drei
der 63 Netze alle drei Ziele fehlerfrei. Das sind `back4-fixed-x2`
bei 16530, `back12-fixed-x2` bei 16531 und `growth-mid-x2` bei
16532. Wachstum ist hier keine notwendige Bedingung.
`back4-mid-x2` besteht über alle fünf Abstände und die einfache
Anweisung gemeinsam bei 71, 57 und 70 von je 72 Gruppen. Die
neuen Starts sollen zeigen, ob diese Leistung reproduzierbar ist.

## Aufwand

| Serie | Graphen | Übergänge je Graph | CPU-s Training | CPU-s Einfrieren und Einzeltests | CPU-s Folgen | Max. Prozess-RSS KiB |
|---|---:|---:|---:|---:|---:|---:|
| Abstände | 72 | 263.088 oder 267.084 | 1.083,32 | 4,02 | 236,67 | 83.596 |
| Anfangswerte | 63 | 267.084 oder 534.168 | 1.400,82 | 3,57 | 201,80 | 86.708 |

Je Durchgang 103.680 Zielzeichen und 51.840 zusätzliche Takte vor
einer Antwort. Start mit 54 Neuronen und 945 Kontakten, im Wachstum
am Ende 86 Neuronen mit 1.241–1.323 Kontakten. Rückwege ersetzen
gleich viele interne Kontakte. Zwischen den Fragen wird kein Zustand
zurückgesetzt. Die Lösungsvorgaben werden nur für Training und
Bewertung verwendet.

~~~sh
cd docs/benchmarks
python3 -B tools/dialog_word_rule_spacing.py dialog-words/rule-spacing.json.gz
python3 -B tools/dialog_word_rule_retention.py dialog-words/rule-retention.json.gz
~~~

[Abstände](tools/dialog_word_rule_spacing.py) · [Anfangswerte](tools/dialog_word_rule_retention.py)
