# Eine Anweisung am Verb unterscheiden

Beim Vergleich von „Gib“ und „Lass“ lösen zwei von drei Netzen mit dem Zusatzterm mehr Korrekturen und mehr fortlaufende Aufgaben als die gleich angeordneten Kontrollen. Beim dritten Start scheitern beide Verfahren bereits an den Einzelaufgaben. Das ist der einzige der drei Vergleiche, der die [vorher festgelegten Anforderungen](dialog-words-rule-axis-protocol.md) dieses Piloten erfüllt.

## Ergebnisse auf denselben Aufgaben

Jede Einzelgruppe verlangt alle vier deutschen Anweisungen zu einem neuen Buchstabenpaar. Die nächste Spalte verlangt zu vier Anweisungen jeweils acht korrekte Antworten in Folge. Die letzte Spalte verlangt alle 48 Verläufe einer Regelkorrektur, einschließlich der längsten Pause mit 15 neutralen Aufgaben. Jede Antwort muss auch mit dem Punkt enden. Ausgewertet werden jeweils die am Ende eingefrorenen Netze.

| Paarung | Zusatzterm | Einzelgruppen / 36 | Achterfolgen / 432 | Korrekturen / 216 |
|---|---|---:|---:|---:|
| Verb | aus | 24 | 127 | 0 |
| Verb | an | 24 | 288 | 132 |
| Position | aus | 36 | 259 | 54 |
| Position | an | 31 | 288 | 144 |
| Abwechselnd | aus | 36 | 76 | 65 |
| Abwechselnd | an | 36 | 425 | 72 |

| Start | Verb, Korrekturen ohne → mit | Position | Abwechselnd |
|---|---:|---:|---:|
| 16530 | 0 → 0 | 0 → 0 | 0 → 0 |
| 16531 | 0 → 60 | 0 → 72 | 65 → 72 |
| 16532 | 0 → 72 | 54 → 72 | 0 → 0 |

Die wechselnde Paarung löst 425 von 432 Achterfolgen. Zwei Netze davon lösen zwar 140 und 141 von 144 Achterfolgen, aber keine einzige Korrekturgruppe. Eine Anweisung anwenden und eine alte Anweisung zuverlässig ersetzen sind getrennte Anforderungen.

## Was wird dabei gelernt?

Jeder Batch enthält dieselben vollständigen Dialoge. Die Kontrollläufe unterscheiden sich in der Reihenfolge innerhalb des Batches. Schon dabei schwanken die Endstände stark. Die Ursache dieser Empfindlichkeit ist offen. Die drei Starts waren aus früherer Entwicklung bekannt. Der Vergleich eignet sich zur Wahl eines Folgeversuchs.

Bei der Verb-Paarung unterscheiden sich die verglichenen Äußerungen in jedem Anweisungssatz nur im Verb. Das Netzwerk erhält weiterhin die normalen Antwortziele und lernt zusätzlich, wie sich die Vorliebe für einen Buchstaben zwischen zwei Verläufen verändern soll. Die [Ableitung in Lean](https://github.com/SirGator/NERVA_Math/blob/ae11ba1/src/NERVA/Dynamics/DialogueContrast.lean) zeigt, welchen Teil der Antwort diese zusätzliche Zielfunktion offenlässt. Der Vergleich ist nur im Training aktiv. Ein- und Ausgabe bleiben einzelne, fest zugeordnete Neuronen.

## Nachprüfung

Die 18 CPU-Läufe verbrauchten zusammen 2.468,661 CPU-Sekunden im Training, 11,595 bei den Einzelfragen, 0,605 beim Export und 458,693 bei den fortlaufenden Tests. Das höchste gemessene Prozessmaximum betrug 89.072 KiB. Der Prüfer rekonstruiert jeden Batch und die jeweils 19.440 zusätzlichen Gewichtseinheiten pro Kontrastlauf über die Berichtsintervalle.

~~~sh
python3 -B docs/benchmarks/tools/dialog_word_rule_axis.py docs/benchmarks/dialog-words/rule-axis.json.gz
~~~

[Messungen](dialog-words/rule-axis.json.gz) · [Prüfer](tools/dialog_word_rule_axis.py) · [Versuchsplan](dialog-words-rule-axis-protocol.md)
