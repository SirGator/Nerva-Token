# Deutsche Korrekturen bei fester Reihenfolge der Aufgaben

**Die zweite Serie mit 20 neuen Starts erreicht den früheren Gewinn durch den Verbvergleich nicht.** Der direkte Vergleich von „Gib“ und „Lass“ bringt gegenüber demselben Training ohne zusätzlichen Verlust 121 weitere vollständige Korrekturgruppen. Im [Protokoll](dialog-words-rule-partners-protocol.md) waren 216 gefordert. Bei vier Starts steigt die Zahl, bei 14 bleibt sie gleich, bei zwei fällt sie. Gefordert waren 14 strikte Verbesserungen.

## Durchgehende Gespräche

Eine Korrekturgruppe umfasst alle Wechsel zwischen den vier bekannten Anweisungen. Jede muss bei derselben Vorgeschichte und demselben neuen Buchstabenpaar für alle drei Abstände gelingen. Es zählen alle 48 frei generierten Verläufe einschließlich der Satzzeichen. Die acht Entscheidungen der Achtergruppen verwenden eine einzige Anweisung und mehrere neue Paare. Einzelgruppen verlangen unter allen vier Anweisungen die richtige Auswahl bei einem neuen Buchstabenpaar.

| Zusatzvergleich beim Lernen | Einzelgruppen /240 | Achtergruppen /2.880 | Sofort /1.440 | Nach 3 Zwischenfragen | Nach 15 | Alle Abstände /1.440 | Starts mit ≥54 von 72 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ohne | 237 | 2.053 | 1.414 | 1.082 | 767 | 762 | 9 |
| Verb | 230 | 2.182 | 1.349 | 1.098 | 884 | 883 | 12 |
| Positionswort | 234 | 2.323 | 1.327 | 1.158 | 806 | 806 | 10 |
| Abwechselnd | 240 | 2.298 | 1.427 | 1.115 | 740 | 740 | 9 |

Die Variante mit Verbvergleich gewinnt gegenüber dem Positionswort 77 Gruppen bei acht Starts mit Vorteil. Die vorab geforderten Werte lagen bei 144 und 14. Der Wechsel zwischen beiden Vergleichen gewinnt auf den Achtergruppen 245 statt der geforderten 576 bei 13 statt 14 Starts. Keine der vier Varianten erreicht das gemeinsame absolute Ziel.

Die Verschiebung zwischen sofortigen und späteren Antworten ist wichtig. Mit Verbvergleich gelingen sofort 65 Gruppen weniger, nach 15 Zwischenfragen 117 mehr. Im Start 17025 gelingt die Korrektur bei allen Abständen mit Vergleich in 72 Gruppen, ohne Vergleich in keiner. In 17008 fällt die Zahl von 41 auf null. Auf den einzelnen Aufgaben erreicht der abwechselnde Vergleich alle 240 Gruppen, nach 15 Zwischenfragen nur noch 740 von 1.440. Sehr gute erste Antworten reichen für die Stabilität des Gesprächs nicht aus.

## Bezug zur ersten Serie

In der [vorherigen Serie](dialog-words-rule-axis-check.md) mit Startwerten 16988 bis 17007 stieg der Wert für die Korrekturen von 684 auf 1.214 und der für Achtergruppen von 1.536 auf 2.526. Wir behalten beide Messungen bei. Hier verwenden wir 17008 bis 17027. Der Start beeinflusst sowohl die Gewichte und Struktur als auch die Belegung der geübten und unbekannten Buchstabenpaare und die zeitliche Anordnung der Übungen. Die Differenz zwischen den Serien lässt sich keinem dieser Faktoren einzeln zuschreiben.

Innerhalb eines Starts sind diesmal alle Trainingszeilen, ihre Reihenfolge und die Anordnung der Antwortpositionen in den vier Bedingungen identisch. Nur die Bildung des zusätzlichen Verlustes wechselt. Vergleiche der Positionswörter verwenden die Plätze 0 und 2 sowie 1 und 3 in jeder Vierergruppe. Beim Verbvergleich sind es 0 und 1 sowie 2 und 3. Die zusätzlichen Vergleiche werden nach dem Training vollständig entfernt. In allen Fällen trifft das Netzwerk die Entscheidung aus den Aktivitäten der direkt zugeordneten Ausgabeneuronen.

Bei der [erneuten Ausführung der ersten 40 Vergleichsläufe](dialog-words-rule-replay.md)
stimmten alle 160 Modellexporte mit den damaligen Prüfsummen überein.

## Messaufwand

80 Graphen mit 2.160 Updates zu je 24 Fragen. Insgesamt 9.136,135 CPU-Sekunden im Training, 42,268 in den Einzelprüfungen, 1,887 beim Export und 1.625,497 bei fortlaufenden Antworten. Maximal gemessener Prozess-RSS 118.524 KiB.

~~~sh
python3 -B docs/benchmarks/tools/dialog_word_rule_partners.py docs/benchmarks/dialog-words/rule-partners.json.gz
~~~

[Protokoll](dialog-words-rule-partners-protocol.md) · [Messungen](dialog-words/rule-partners.json.gz) · [Prüfung](tools/dialog_word_rule_partners.py)
