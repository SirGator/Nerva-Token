# Zweimal dieselben deutschen Übungen

Im ersten [gemischten Durchgang](dialog-words-rule-lessons.md) erreicht `fast-random` 34 von 36 vollständigen Einzelgruppen, aber keine einzige Korrekturgruppe. Nach zwei unterschiedlich gemischten Durchgängen sind es **35 von 36 Einzelgruppen und 136 von 216 Korrekturgruppen**. Die aufsteigend sortierte Folge mit denselben Übungen erreicht fünf Einzelgruppen und keine Korrekturgruppe. Die Unterschiede zwischen Starts bleiben groß.

## Derselbe Inhalt in vier Reihenfolgen

Anregung für den Vergleich ist eine [Studie zum Wechsel zwischen Aufgaben beim Üben](https://pubmed.ncbi.nlm.nih.gov/33796961/). Die hier gemessenen Unterschiede betreffen künstliche neuronale Netze mit geänderten Übungsfolgen und Trainingsphasen.

Alle vier Varianten üben dieselben 2.160 Batches zweimal. Bei `mixed` werden sie pro Durchgang neu gemischt, bei `repeat` in exakt derselben gemischten Reihenfolge wiederholt. `stages` sortiert alle 4.320 Batches stabil nach Gesprächslänge. `finish` sortiert nur die zweite Hälfte. Die Anzahl der Antwortziele und der Wechsel zwischen Anweisungen bleibt gleich. Die [Aufgaben und Wertung](dialog-words-rule-lessons.md) bleiben unverändert.

| Netz | Folge | Einzelpaare /36 | Ganze Reihen /432 | Korrekturgruppen /216 | Korrekturen je Start /72 |
| --- | --- | ---: | ---: | ---: | --- |
| fast | mixed | 35 | 266 | 136 | 72, 0, 64 |
| fast | repeat | 36 | 144 | 72 | 72, 0, 0 |
| fast | stages | 5 | 0 | 0 | 0, 0, 0 |
| fast | finish | 33 | 156 | 72 | 72, 0, 0 |
| back4 | mixed | 20 | 109 | 59 | 0, 0, 59 |
| back4 | repeat | 22 | 142 | 67 | 0, 0, 67 |
| back4 | stages | 10 | 22 | 5 | 0, 5, 0 |
| back4 | finish | 16 | 0 | 0 | 0, 0, 0 |

Reihenfolge der Starts 16530, 16531 und 16532. `fast-mixed` am zweiten Start löst jedes Einzelpaar und keine gemeinsame Achterreihe. `fast-stages` sinkt in der Einzelprüfung von 35 nach der Hälfte auf 5 am Ende. Dieser Abfall spricht dafür, den Erhalt bereits gelernter Teilfähigkeiten während des Trainings mitzubeobachten. Der Vergleich eines mit zwei Durchgängen verändert auch die absoluten Grenzen der drei Plastizitätsphasen.

Das [Prüfprotokoll für 20 neue Starts](dialog-words-rule-trial-protocol.md) wurde nach dem ersten Erfolg beim Entwicklungsstart 16530 und vor Abschluss der restlichen Pilotläufe festgelegt.

## Aufwand

24 CPU-Läufe mit je 1.332.000 Übergängen und 207.360 Antwortzielen, zuletzt 164 Neuronen und 3.670 oder 3.671 Synapsen. Abgeschlossene Trainings summieren sich auf 4.840,1 s Laufzeit und 4.733,2 s CPU-Zeit. Die fortlaufenden Tests belegen 543,0 und 527,4 s, die Einzeltests und Exporte zusammen 15,7 und 14,5 s. Maximale gemeldete Prozessspitze 111.572 KiB. Zwei unterbrochene Serien wurden aus vollständigen Einzelmessungen und neu gestarteten fehlenden Läufen zusammengeführt. Verworfene Teilläufe sind nicht in den Zeiten enthalten.

~~~sh
python3 -B docs/benchmarks/tools/dialog_word_rule_rehearsal.py \
  docs/benchmarks/dialog-words/rule-rehearsal.json.gz
~~~
