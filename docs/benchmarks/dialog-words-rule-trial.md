# Regeln länger und in gemischter Reihenfolge üben

**Keine der vier [vorab festgelegten Anforderungen](dialog-words-rule-trial-protocol.md) ist erfüllt.** Mit zwei gemischten Durchgängen lösen die Netze 798 von 1.440 Korrekturgruppen. Das liegt vor den 490 bei sortierten Batches und den 357 nach einem Durchgang. Die Mehrleistung verteilt sich aber auf zu wenige unabhängige Starts.

## Was muss das Netz leisten?

„Gib den ersten Buchstaben aus“ und „Lass den ersten Buchstaben aus“ verlangen auf demselben Paar verschiedene Antworten. Die Anweisung kann in einem laufenden Gespräch wechseln. Jedes neue Paar wurde in beiden Richtungen vom Training ausgeschlossen. Alle vier Anweisungen sind bekannt. Das Netz schreibt pro Runde einen Buchstaben und einen Punkt und verarbeitet seine Antwort selbst weiter.

Eine Korrekturgruppe umfasst sämtliche 16 Kombinationen aus alter und neuer Anweisung, jeweils mit null, drei und 15 weiteren neutralen Anfragen nach dem Wechsel. Bei diesen Anfragen sind beide Buchstaben gleich. Alle 48 Verläufe müssen fehlerfrei sein. Die Achtergruppen prüfen separat, ob eine einzige Anweisung acht **kontextabhängige Auswahlentscheidungen** in Folge steuern kann. Die Wertung verlangt alle vier Anweisungen pro Folge.

| Training | Einzelgruppen /240 | Achtergruppen /2.880 | Korrektur, Abstand 0 /1.440 | Nach 3 | Nach 15 | Alle Abstände /1.440 | Starts mit ≥54 von 72 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fast-mixed | 191 | 1.765 | 1.036 | 920 | 802 | 798 | 11 |
| fast-stages | 145 | 1.201 | 762 | 620 | 495 | 490 | 7 |
| fast-once | 200 | 826 | 1.075 | 498 | 357 | 357 | 5 |
| back4-mixed | 154 | 457 | 537 | 209 | 129 | 122 | 1 |

Das Hauptverfahren benötigt 1.080 vollständige Korrekturgruppen und 14 zuverlässige Starts. Für die Achterfolgen waren 2.304 Gruppen verlangt. Gegenüber `fast-stages` beträgt der Gewinn 308 bei 11 besseren, fünf gleichen und vier schlechteren Starts. Gegenüber `fast-once` sind es 441 bei zwölf besseren, fünf gleichen und drei schlechteren Starts. Beide Unterschiede übertreffen die geforderte Gruppenanzahl, beide bleiben unter 14 strikten Gewinnen.

Ein Durchgang reicht für mehr Einzelgruppen als zwei, ebenso für mehr Korrekturen ohne anschließende Ablenkung. Der größte Unterschied zugunsten der Wiederholung zeigt sich nach 15 Zwischenfragen. Die zusätzlichen Übungen verschieben auch die Zeitpunkte der Phasenwechsel. Eine pauschale Empfehlung für mehr Training lässt sich daraus nicht ableiten.

## Streuung

Die vollständigen Korrekturgruppen des Hauptverfahrens für die Starts 16968 bis 16987 lauten der Reihe nach

~~~text
72 0 54 68 72 72 72 72 72 0 72 0 0 0 0 71 72 0 0 29
~~~

Acht Netze erreichen 72 von 72 und acht kein einziges vollständiges Ergebnis. Der strenge Gruppentest kann schon an einem Fehler unter den 48 Verläufen scheitern. Ein Wert von null bedeutet daher nicht, dass die Anweisung nie korrekt ausgeführt wurde.

## Nachprüfung

80 Netze, 20 neue Starts, vier Bedingungen. Die protokollierten CPU-Zeiten der abgeschlossenen Läufe betragen zusammen 14.096,010 s für das Training, 47,583 s für die Einzeltests, 2,288 s für die Exporte und 1.881,124 s für die fortlaufenden Prüfungen. Größtes gemessenes Prozessmaximum 123.908 KiB. Beim Wiederaufnehmen wurden vollständig vermessene Netze anhand von Gewichtsdateien, Lernplänen und Programmprüfsummen überprüft. Abgebrochene Teilläufe sind in den Summen nicht enthalten.

~~~sh
python3 -B docs/benchmarks/tools/dialog_word_rule_trial.py docs/benchmarks/dialog-words/rule-trial.json.gz
~~~

[Messungen](dialog-words/rule-trial.json.gz) · [Prüfer](tools/dialog_word_rule_trial.py) · [Versuchsplan](dialog-words-rule-trial-protocol.md)
