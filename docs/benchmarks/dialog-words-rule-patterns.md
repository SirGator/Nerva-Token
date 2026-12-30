# Die Anweisung vor dem ersten Inhaltswort

Bei vollständig geübten Anweisungen gibt es in zwei Zellkonfigurationen sehr ähnliche Muster für die Wahl des ersten bzw. zweiten Wortes. In einer davon ist die gemessene Aktivitätsdifferenz jedoch sehr klein. **Übereinstimmung allein reicht hier als Indikator für erfolgreiche Wortwahl nicht aus.**

## Was wird verglichen?

Wir spielen die [24 eingefrorenen Netze](dialog-words-rule-combinations.md) erneut durch. In „Streiche das erste Wort. Haus Baum?“ endet Schritt 8 vor „erste“, Schritt 10 danach und Schritt 18 vor „Haus“. Nach dem Fragezeichen und einem Schritt ohne Eingabe folgt Schritt 27 unmittelbar vor der Antwort. Bei allen 4.608 letzten Messpunkten ist das stärkste Ausgabeneuron mit der ersten ursprünglich generierten Antwortentscheidung identisch.

Die 16 Anweisungen zerfallen in acht stets geübte und acht weitere. Letztere sind in `cycle` ungeübt, in `bridge` zur Hälfte und in `full` vollständig geübt. In jeder Hälfte ziehen wir die mittlere Aktivität für die Wahl des zweiten von der für die Wahl des ersten Worts ab und teilen durch zwei. Jedes Verb und jedes Positionswort kommt auf beiden Seiten gleich oft vor. Der [Lean-Beweis](https://github.com/SirGator/NERVA_Math/blob/16a20eb/docs/rule-patterns.md) zeigt, dass sich additive Einzelwortbeiträge innerhalb jeder Hälfte aufheben.

C und U sind die beiden so gebildeten Vektoren. Die Übereinstimmung ρ ist zweimal ihr Skalarprodukt geteilt durch die Summe ihrer quadrierten Längen, bei zwei Nullvektoren null. Sie liegt zwischen −1 und 1. RMS ist die Wurzel des mittleren Quadrats über die Zellen. Bei Schritt 27 wird jedes der zwölf neuen Wortpaare einzeln kontrastiert. Erst danach fassen wir die Vektoren durch Aneinanderhängen zusammen. Kein Klassifikator, kein Nachtraining.

## Innere Zellen

Median je Spalte über vier Startnetze, je 64 innere Zellen. „Alle“ verlangt alle 16 korrekten Ausgaben einschließlich Punkt pro neuem Wortpaar. Bei Schritt 8 ergibt die Negativkontrolle überall exakt null.

| Training | ρ Schritt 10 | ρ Schritt 18 | RMS C bei 18 | RMS U bei 18 | ρ Schritt 27 | Alle /48 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fast-cycle | 0,270 | 0,187 | 0,06293 | 0,01357 | 0,079 | 2 |
| fast-bridge | 0,261 | 0,193 | 0,04815 | 0,01143 | 0,724 | 2 |
| fast-full | 0,958 | 0,999 | 0,04098 | 0,04144 | 0,999 | 26 |
| back4-cycle | 0,194 | −0,048 | 0,000207 | 0,000072 | 0,532 | 0 |
| back4-bridge | 0,549 | 0,481 | 0,000150 | 0,000099 | 0,651 | 0 |
| back4-full | 0,877 | 0,946 | 0,000142 | 0,000143 | 0,962 | 0 |

Bei `fast-full` und `back4-full` weichen die Mediane der beiden Kontraststärken vor den Inhaltswörtern um etwa den Faktor 290 voneinander ab. Die Ausgabeneuronen zeigen dort ebenfalls ähnliche Richtungen (ρ = 0,995 und 0,971). Die Unterschiede der Zellkonfigurationen betreffen mehrere Startparameter. Aus dem Verhältnis folgt kein optimaler Verstärkungsfaktor.

Auch innerhalb von `fast-full` unterscheiden sich die vier Läufe. In der Reihenfolge 16530 bis 16533 liegen die Werte von ρ vor den Inhaltswörtern bei 0,485, 1,000, 0,998 und 0,999. Die Netze lösen 0, 12, 2 und 12 vollständige Gruppen. In `fast-bridge` fällt bei Start 16531 die Übereinstimmung auf −0,145. Dieses Netz bewältigt alle zwölf geübten Anweisungen auf jedem neuen Paar und scheitert systematisch an einzelnen neuen Kombinationen.

Die Messung ist explorativ. Ein positiver Wert beschreibt ähnliche Wechselwirkungen in zwei Aufgabenhälften. Er belegt weder eine allgemeine Bedeutungsrepräsentation noch eine kausale Wirkung auf das nächste Token.

## Reproduktion

5.760 Populationsmessungen mit je 236 Werten, 7,11 CPU-Sekunden für die Modellaufrufe und maximal 43.196 KiB Prozess-RSS. Die [Rohdaten](dialog-words/rule-patterns.json.gz) enthalten die Aktivitätswerte im Float32-Format. Die Prüfung kontrolliert Eingabeverlauf, Schrittzahl bei der Aufnahme, Modellzuordnung, vollständige Zellgruppen und die Übereinstimmung mit den freien Antworten.

~~~sh
python3 -B docs/benchmarks/tools/dialog_word_rule_patterns.py docs/benchmarks/dialog-words/rule-patterns.json.gz
~~~

Für eine Neuaufnahme mit den Originalnetzen die Messdatei durch einen freien Zielpfad ersetzen und `--source docs/benchmarks/dialog-words/rule-combinations.json.gz --root VERZEICHNIS --binary PROGRAMM` ergänzen. Das Verzeichnis enthält die Netze unter `ARM/START/model.nvt`. Für die Neuaufnahme wird dieselbe Programmdatei wie bei deren Training geprüft.
