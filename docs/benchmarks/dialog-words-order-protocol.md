# Prüfplan für die Entwicklung der Gleichheitsentscheidung

In der Voruntersuchung mit drei bereits verwendeten Startgraphen konnte
eine zweistufige Übung mit einem Takt je Zeichen und zwei zusätzlichen
Takten vor der Antwort beide Schwierigkeiten gleichzeitig lösen.
`AB?AB` verlangt `1.` und `AB?BA` verlangt `2.`. Für die Gleichheit
zählt die Buchstabenfolge. Aus dem Namen allein ist keine Eigenschaft
abzuleiten.

## Unabhängige Prüfung

Wir verwenden 20 neue Starts (16608 bis 16627), jeweils mit der
bisherigen Permutation der sechs Zeichen, 18 Übungsnamen und 12 neuen
Namen. Beide Orientierungen eines Namens liegen im selben Teil. Wir
trainieren den direkten Graphen mit 32 inneren und 22 Portzellen,
945 Synapsen, lokaler Kurzzeitdynamik, fester Struktur und demselben
Zellupdate wie bei der [Bindung](dialog-words-binding.md). Pro Start
und Verfahren 2448 Updates mit je 24 Vergleichen. Die erste Hälfte
besteht aus Vergleichen mit der Umkehrung, die zweite enthält zusätzlich
Abweichungen an nur einer Stelle. Die Hälfte jedes Batches sind positive
Beispiele. In der zweiten Hälfte sind die negativen Beispiele zur Hälfte
Umkehrungen und zu je einem Viertel Abweichungen an erster oder zweiter
Stelle. Geprüft werden auch Kombinationen, die so nie geübt wurden.

| Verfahren | Sichtbare Frage | Lernreihenfolge |
|---|---|---|
| A | `AB?AB` | Erst Umkehrungen, dann gemischt |
| B | `AB?AB` | Dieselben Batches durchmischt |
| C | `AB¦?AB¦` | Wie A |
| D | `AB¦?AB¦` | Wie B |
| E | `¦AB?¦AB` | Wie A |
| F | `A¦B?A¦B` | Wie A |

`¦` steht in der Tabelle für das einzelne Zeichen U+007C. Die Längen
sind innerhalb der Paare A/B und C/D sowie für C/E/F identisch. Jeder
Reiz aktiviert genau einen Eingangsport. Es gibt keine gesonderte
Erkennung von Wortgrenzen im Netz.

## Entscheidung

Ein Name ist vollständig gelöst, wenn er gegen alle 12 neuen Namen
einschließlich seiner selbst richtig behandelt wird, mit korrektem
Abschlusszeichen. **Primär** erwarten wir nach dem letzten Update
bei A mindestens 48 zusätzliche vollständig gelöste Namen von 240
gegenüber B und mehr vollständige Namen in mindestens 12 von 20
Starts. Als zusätzliche Zuverlässigkeitsgrenze gelten mindestens
16 Starts mit jeweils mindestens 10/12 vollständigen neuen und 15/18
vollständigen geübten Namen. Wir berichten die Zwischenstände und
getrennt die Leistung bei Umkehrungen. C bis F untersuchen die
Position eines zusätzlichen Reizes und dienen der Diagnose.
Erfolg bei dieser Prüfung beweist weder das Erlernen einer Kategorie
noch die Zuordnung einer beliebigen Eigenschaft zu mehreren Namen.
