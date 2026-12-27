# Vierergruppen im Training lösen die Ortsbindung bislang nicht

**0 von 96 vollständigen Fragepaaren** in jedem der zehn Läufe. Der [Vorabplan](direct-binding-crossed-loss-protocol.md) verlangte 68 Paare für die Wiederholung. Der unabhängige Testsatz bleibt geschlossen. Die Tabelle bezieht sich auf den einzigen Entwicklungsstart 14701 mit 192 freien Fortsetzungen. Ein Paar besitzt dieselbe Vorgeschichte und fragt zuerst nach unterschiedlichen Orten.

| Verlust | Schritte | Verb-NLL | Erstes Verb richtig /192 | Geändert /96 | Beide ersten richtig /96 | Exakte Fortsetzungen /192 |
|---|---:|---:|---:|---:|---:|---:|
| four | 3 | 2,145 | 37 | 15 | 0 | 1 |
| four-pairs | 3 | 2,786 | 45 | 7 | 0 | 0 |
| four-joint | 3 | 2,116 | 53 | 7 | 0 | 3 |
| four-sharp | 3 | 2,745 | 41 | 21 | 1 | 1 |
| four-strong | 3 | 2,739 | 19 | 24 | 0 | 1 |
| four | 6 | 2,728 | 33 | 9 | 0 | 0 |
| four-pairs | 6 | 2,811 | 20 | 40 | 0 | 0 |
| four-joint | 6 | 2,575 | 18 | 27 | 0 | 0 |
| four-sharp | 6 | 2,595 | 18 | 23 | 0 | 0 |
| four-strong | 6 | 2,530 | 26 | 58 | 1 | 0 |

Mit hohem Zusatzgewicht und sechs Schritten ändert sich bei 58 Fragepaaren die erste Ausgabe. Nur einmal sind beide Wörter richtig. Der nach dem Plan erstplatzierte Lauf four-joint mit drei Schritten nennt 53-mal den erfragten und 52-mal den anderen Tierlaut. 87 Antworten beginnen mit etwas anderem. Die beiden Tiere wirken sich auf viele Antworten aus. Die Auswahl anhand des erfragten Orts bleibt unzuverlässig. Auch ohne Zwischensatz sind es hier nur fünf vollständige Fortsetzungen und keine vollständigen Paare. Wir prüfen deshalb [die einfachsten Teilentscheidungen](direct-binding-micro-protocol.md) getrennt.

Pro Lauf 3.072 Updates mit insgesamt 344.064 Zielübergängen. Die nominellen Vorwärtsschritte der Trainingsdaten betragen 1.032.192 bzw. 2.064.384. Die Berechnung der Kontraste erfordert zusätzliche Auswertungen. Summierte Laufzeit der zehn parallelen CPU-Prozesse 5.304,3 s, höchster Einzel-RSS 26.180 KiB. Der direkte Graph bleibt bei 1.000 Zellen, 16.000 Kanten und 109 Symbolen. Die Zusatzaufgabe benötigt keine Eingriffe bei der Generierung.

[Messungen](direct-binding-crossed-loss/results.tsv) · [Alle freien Antworten einschließlich Kontrollen](direct-binding-crossed-loss/free.tsv) · [Prüfung der Ortswechsel](tools/direct_course.py)

~~~bash
python3 -B docs/benchmarks/tools/direct_course.py --squares --jobs 5
python3 -B docs/benchmarks/tools/direct_course.py --squares --report docs/benchmarks/direct-binding-crossed-loss
~~~
