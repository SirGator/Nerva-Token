# Zwei mögliche Übergänge zur Antwort

Bisher hängt die Übernahme eines neuen Variablennamens stark vom
[letzten Punkt](dialog-identifier-pause.md) ab. In dieser explorativen
Reihe wird jede der 8.064 bisherigen Aufgaben neunmal in jeder von zwei
Versionen geübt. Genau 2.688 Zeilen unterscheiden sich im letzten
Punkt. Bei den übrigen sind beide Versionen gleich. Die 514 Ports
bleiben unverändert.

Die Bedingungen verändern die zeitliche Verteilung der Versionen.
Im ersten Durchlauf von `mix` bekommt die erste Hälfte des Korpus
die Variante ohne Punkt, die zweite Hälfte die Variante mit Punkt.
Im zweiten Durchlauf wird die Zuordnung vertauscht. `parallel` zeigt
jeweils eine Hälfte des Korpus in beiden Formen, dann die andere.
`alternate` wechselt nach einer ganzen Epoche die Form. `add` und
`drop` wechseln erst nach neun Epochen. Alle erhalten 4.536 Updates,
6.109.254 Übergänge und 963.486 überwachte Zielentscheidungen.
Zusätzlich wird `mix` mit dem kürzeren Zeitplan trainiert.

**Geprüft wird nach neun und 18 Epochen.** Dieselbe Operation auf
demselben unbekannten Namen muss mit und ohne Punkt gelingen. Wir
verlangen zusätzlich beide Buchstabenreihenfolgen und prüfen die
Übertragung auf andere Endzeichen sowie die Position im Auftrag.
Eine abweichende Zeichensetzung ist damit eine kontrollierte
Änderung der Eingabe. Bewertet wird allein der erzeugte Ausdruck
mittels Syntaxbaum. Es wird kein generierter Code ausgeführt.

[Versuchscode](tools/dialog_identifier_endings.py) ·
[Tests](tools/test_dialog_identifier_endings.py)
