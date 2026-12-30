# Neue Wortpaare und neue Anweisungen

Ein Netzwerk kann die zwölf geübten Befehle mit jedem neuen Wortpaar richtig anwenden und gleichzeitig auf einen neuen Befehl für jedes einzelne Paar falsch reagieren. Das geschieht bei Start 16531 im Lauf `fast-bridge`. Bei „Streiche das erste Wort“ gibt das Netz für sämtliche zwölf neuen Paare das erste Wort aus. Es hätte das zweite ausgeben sollen. Es wählt auch bei allen 18 geübten Paaren verschiedener Wörter den falschen Partner.

## Ergebnisse auf neuen Inhalten

Vier Starts mit je zwölf neuen gerichteten Wortpaaren. Die ersten drei Zahlenspalten zählen Gruppen, in denen jeweils jede Anweisung der betreffenden Teilmenge gelingt. Die acht Grundanweisungen sind immer geübt. Der Viererblock mit weiteren Übungen wird ab `bridge` geübt. Die vier Zielanweisungen werden nur in `full` trainiert. Für die letzte Spalte müssen beide Reihenfolgen eines Paares jeweils unter allen 16 Anweisungen gelingen.

| Netz | Acht Grundanweisungen / 48 | Vier weitere / 48 | Vier Zielanweisungen / 48 | Alle 16 / 48 | Beide Richtungen / 24 |
|---|---:|---:|---:|---:|---:|
| fast-cycle | 34 | 15 | 2 | 2 | 0 |
| fast-bridge | 35 | 35 | 3 | 2 | 0 |
| fast-full | 26 | 29 | 27 | 26 | 12 |
| back4-cycle | 2 | 0 | 0 | 0 | 0 |
| back4-bridge | 0 | 2 | 0 | 0 | 0 |
| back4-full | 0 | 0 | 0 | 0 | 0 |

Die [vorab bestimmte Verbesserung](dialog-words-rule-combinations-protocol.md) wurde verfehlt. `fast-bridge` gewinnt gegenüber `fast-cycle` eine statt zwölf Zielgruppen, bei einem statt drei Starts. Die beiden Voraussetzungen von je 36 Gruppen wurden mit 35 und 27 verfehlt. Zwei der vier `fast-full`-Netze lösen alle 16 Anweisungen für alle neuen Inhalte. Der Start beeinflusst, ob bereits die vollständig geübte Aufgabe gelingt.

## Bedingte Auswertung nach dem Versuch

Wie viele der vier fehlenden Anweisungen gelingen, wenn bereits alle zwölf bekannten auf demselben Paar gelingen? Bei `fast-bridge` bleiben 54 von 72 bekannten und 35 von 48 neuen Paaren für diese Prüfung.

| Inhalt | Keine | Eine | Zwei | Drei | Vier |
|---|---:|---:|---:|---:|---:|
| Bekannte Paare | 9 | 17 | 7 | 18 | 3 |
| Neue Paare | 3 | 12 | 9 | 9 | 2 |

Für jede der fehlenden Antworten gibt es drei geübte Fälle, die sie unter einer bestimmten Annahme festlegen. Dazu müssen sich die Entscheidungen für das gleiche Wortpaar aus zwei getrennten binären Merkmalen von Verb und Position ergeben. Die [Ableitung in Lean](https://github.com/SirGator/NERVA_Math/blob/cb628af/docs/rule-combinations.md) zeigt diesen Zusammenhang. Bei 33 der 35 neuen Paare steht mindestens eine tatsächlich ausgegebene Antwort im Widerspruch zu dieser Fortsetzung. Das zeigt, wo die Annahme im getesteten Verhalten scheitert. Eine Aussage über einen bestimmten internen Speicherort folgt daraus nicht.

## Kosten und Daten

24 Netze, 2.160 Updates pro Netz, vier Messzeitpunkte. Gemessene CPU-Zeit 3.824,085 s für das Training, 63,403 s für die Antwortläufe und 1,146 s für den Export. Größtes gemessenes Prozessmaximum 88.508 KiB. Je sechs Inhaltswörter, vier Verben und vier Positionswörter bei festgelegter Antwortlänge. Die vier Entwicklungsstarts erlauben keine Aussage zur Zuverlässigkeit auf neuen Initialisierungen.

~~~sh
python3 -B docs/benchmarks/tools/dialog_word_rule_combinations.py docs/benchmarks/dialog-words/rule-combinations.json.gz
~~~

[Messungen](dialog-words/rule-combinations.json.gz) · [Prüfung](tools/dialog_word_rule_combinations.py) · [Versuchsplan](dialog-words-rule-combinations-protocol.md)
