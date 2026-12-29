# Überträgt sich die kürzere Reizdauer auf deutsche Python-Aufträge?

Bei [kurzen Namen in der Zeichenaufgabe](dialog-words-speed-protocol.md)
helfen zwei Netzwerktakte pro Reiz. Wir ändern jetzt nur die Dauer
von drei auf zwei Takte im [gemeinsamen Wortschatz](dialog-lexicon.md).
Dieselbe Startzahl 16464, dieselbe feste Zuordnung der 514 Eingangs-
und 514 Ausgangszellen, dieselbe anfängliche Topologie und dasselbe
dreiphasige Training einschließlich struktureller Entwicklung.
Keine Pause, keine Erweiterung des Antwortformats. Die GPU rechnet
weniger Netzwerktakte. Die Zahl der Präsentationen bleibt gleich.

Beide früheren Bedingungen `twin` und `pair` werden wiederholt.
Primär betrachten wir `pair` mit unterschiedlichen Buchstaben.
Das [bisherige Kriterium](dialog-lexicon-protocol.md) übertragen wir
auf den Vergleich mit `pair` bei drei Takten. Wir verlangen mindestens
26 von 256 zusätzlich vollständig gelösten Umkehrpaaren und mindestens
160 von 256 Treffern in der Gruppe `combination`. Sekundär beobachten
wir bei allen 8.064 Trainingsfragen und allen 512 neuen Namensfragen
die beiden Stellen des Namens sowie die weitere Antwort, jeweils
nach 6, 12 und 18 Epochen.

Die frühe Antwort kann den letzten Eingabereiz bei zwei Takten erst
verzögert nutzen. Im Dialog ist der letzte Reiz die feste Grenze zum
Antwortbeginn. Die übrigen sprachlichen Reize liegen weiter zurück.
Die Übertragung auf die längeren Aufgaben ist offen. Der Prüfstand
wurde schon zur Entwicklung verwendet. Es handelt sich um einen
gezielten Vergleich im selben Beispielbestand.
