# Eine Regel lernen, behalten und ändern

Ein Netz mit 164 Neuronen kann die hier untersuchten vier deutschen Anweisungen auf neue Buchstabenpaare anwenden und die neueste Anweisung über 15 Zwischenfragen behalten. **Das gelang einem von 48 trainierten Netzen**, bei `fast-four` am Start 16532. Die beiden anderen Starts derselben Variante lösten keine vollständige Einzelgruppe. Deshalb ist dieses Modell ein ausgewähltes Funktionsbeispiel.

## Was wird gezählt?

Die [Anweisungen](dialog-words-rule-german.md) „Gib den ersten Buchstaben aus“ und „Lass den ersten Buchstaben aus“ fordern bei derselben Frage unterschiedliche Antworten. „zweiten“ kehrt die Zuordnung jeweils um. Pro Start bleiben zwölf gerichtete Paare vollständig zurückgehalten. Für eine richtige Gruppe muss das Netz jedes Mal Buchstabe und Punkt frei aus allen 50 Ports erzeugen. Die Länge von zwei Tokens wird vorgegeben. Die Antworten laufen als Eingaben weiter. Nur der Beginn eines unabhängigen Gesprächs initialisiert das Netz.

* **Einzeln** verlangt alle vier Anweisungen pro ungeübtem Paar.
* **Reihe** verlangt alle acht Antworten zu wechselnden ungeübten Paaren nach einer einmaligen Anweisung, ebenfalls unter allen vier Anweisungen.
* **Korrektur** verwendet drei neutrale Fragen wie `A A?`, eine zweite Anweisung und null, drei oder 15 weitere neutrale Fragen vor der entscheidenden Frage. Pro Gruppe müssen alle 16 Anweisungskombinationen bei allen drei Abständen einschließlich aller Zwischenantworten gelingen. Eine neue Anweisung kann die Bedeutung ändern oder beibehalten.

Jede Zelle zeigt **Einzeln / Reihe / Korrektur**, summiert über die drei bekannten Entwicklungsstarts 16530 bis 16532. Die Maxima sind 36 / 432 / 216. Beide Initialisierungen haben vier Rückkontakte pro Eingangsneuron. `back4` beginnt bei einem Speicherfaktor von 0,65 und einem rekurrenten Koeffizienten von −1, `fast` bei 0,3 und −4. Beide Änderungen wirken gemeinsam.

| Übung | Übergänge je Netz | back4 | fast |
| --- | ---: | ---: | ---: |
| steps | 666.000 | 8 / 0 / 0 | 9 / 8 / 0 |
| random | 666.000 | 17 / 0 / 0 | 34 / 113 / 0 |
| jump | 627.480 | 1 / 0 / 0 | 13 / 0 / 0 |
| interleave | 627.480 | 0 / 0 / 0 | 24 / 0 / 0 |
| pairs | 425.520 | 0 / 0 / 0 | 0 / 0 / 0 |
| six | 444.960 | 8 / 0 / 0 | 7 / 0 / 0 |
| four | 444.960 | 0 / 0 / 0 | 12 / 144 / 72 |
| dense | 876.960 | 0 / 0 / 0 | 0 / 0 / 0 |

## Was unterscheidet die Übungen?

Alle Pläne verwenden 2.160 Updates zu je 24 Fragen und insgesamt 103.680 Antwortziele. `steps` beginnt mit 1.080 Batches Einzelfragen. Es folgen je 360 Batches mit zwei, vier und zwölf Fragen pro Verlauf. `random` mischt dieselben Batches. `jump` wechselt nach der Hälfte unmittelbar zu zwölf. `interleave` verschränkt die beiden Hälften von `jump`.

`pairs` übt immer zwölf, `six` immer sechs zusammenhängende Fragen. In jeder der zwei Fassungen werden dieselben Verben und entgegengesetzte Ordnungswörter benutzt. Zwischen den Anweisungszeitpunkten im Verlauf kann das Verb wechseln. `four` übt alle vier Fassungen jeder Sechserfolge gemeinsam. So sinkt die Zahl verschiedener Fragen innerhalb eines Updates. `dense` wiederholt bei jeder der zwölf Fragen eine vollständige Anweisung. Die verschiedenen Gruppierungen ändern auch die Anzahl unabhängiger Trajektorien.

Bei `fast-random` erreichen die drei Starts 11, 12 und 11 vollständige Einzelgruppen und 0, 112 und 1 vollständige Reihen. Trotz der guten Einzelleistung scheitert jeder Start an der gemeinsamen Korrekturprüfung. Der [zweite Durchgang](dialog-words-rule-rehearsal.md) untersucht diese Lücke mit identischen Batches. Ein [separater Vergleich](dialog-words-rule-axis-protocol.md) verändert die Paarung der Anweisungen.

## Reproduktion

Die 48 CPU-Trainingsläufe enden mit je 32 neuen Neuronen, 64 Relaiskontakten, 768 neu gebildeten Kontakten und 3.670 oder 3.671 Synapsen insgesamt. Summierte Laufzeit und CPU-Zeit für die abgeschlossenen Trainings betragen 4.601,9 und 4.490,5 Sekunden, für die fortlaufenden Tests 1.137,7 und 1.101,6 Sekunden. Einzeltests und Einfrieren zusammen beanspruchen weitere 34,2 und 30,6 Sekunden. Größte gemeldete Prozessspitze 126.232 KiB. Nach einer Unterbrechung wurden fertige Messungen übernommen und fehlende Läufe mit gleicher Konfiguration ergänzt. Die Zahlen enthalten keine verworfenen Teilläufe.

~~~sh
python3 -B docs/benchmarks/tools/dialog_word_rule_lessons.py \
  docs/benchmarks/dialog-words/rule-lessons.json.gz
~~~
