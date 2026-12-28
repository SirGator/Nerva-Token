# Gefrorene Direktmodelle an fortlaufenden Texteingaben

Die [bisherige Messung](direct-local-traces.md) wiederholt dieselbe
Folge aus 16 Aufgaben. Ist mit den neuen lokalen Schreibkoeffizienten
die Wahl der hemmenden Quellen für die Entscheidung wichtig? Funktioniert
das Netz auch aus einer gespeicherten Datei über eine neue Reihenfolge?

## Fortgesetzte Sitzung

20 frische Graphen 15934 bis 15953 mit je zwei Zuordnungen. Training wie
bei der letzten Auswahl. Wir speichern den Graphen, seine langfristigen
Zellparameter, feste Ein- und Ausgabeneuronen und Vokabular. Nach dem
Laden arbeiten wir in einer Sitzung vom Ruhezustand aus. Eingabe über
aufeinanderfolgende Zeilen mit zwei Wörtern. Jede der zwei folgenden
Entscheidungen sieht alle fünf Ausgänge. Die gewählten Tokens werden
wieder eingespeist. Kein Satzabschluss setzt die Dynamik zurück.

Die vier möglichen Aufforderungen werden mit Zurücklegen gezogen.
Reproduzierbare unabhängige Folge je Grundgraph durch SplitMix64 mit
dem Startwert 900000 + Graphnummer, je die zwei höchsten Bits. Dieselbe
Folge in den beiden Zuordnungen und bei allen Eingriffen pro Graph.
Auswertung auf CPU über 8.192 Aufgaben je Modell mit dem gewählten
Profil 0,13 / −12 / −8. Kontrolllauf mit dem alten Profil auf den
ersten 256 Aufgaben. Zusätzlich werden beide Zuordnungen des ersten
Graphen über 8.192 Aufgaben auf CUDA geprüft.

Ziel mindestens 16 von 20 Grundgraphen mit fehlerfreien Antworten
in beiden Zuordnungen. Für die GPU prüfen wir die Tokens und die
maximale Abweichung der direkten Ausgabewerte über die gemeinsame
Vorgeschichte. Der Zeitpunkt der ersten abweichenden Entscheidung
wird berichtet, sofern es eine gibt. Kein Anspruch auf gleiche
Gleitkommawerte. Ein Gleichstand ist ein Fehler.

## Eingriffe

Auf den ersten 256 Aufgaben jeder Folge testen wir mit gleicher
Schreibregel jeweils einzeln gesperrte neu gebildete erregende oder
hemmende Kontakte, vier verschiedene zuordnungsfreie Vertauschungen
der neuen hemmenden Quellen bei festen Einzelgewichten und Empfängern,
sowie die Sperre der ursprünglichen inneren Erregung, der inneren
Hemmung und der Rückwirkung der Ausgänge. Zusätzlich wieder Zufall bei
der Kontaktbildung mit gleicher Polarität je Geburt und Lernen der
Beträge. Keine Änderungen zwischen zwei Entscheidungen. Wir messen die
Anzahl korrekter Folgen und als Maß für Entscheidungssicherheit die
Wahrscheinlichkeit der richtigen **Farbe** (Temperaturfaktor 0,09375)
auf der tatsächlichen Vorgeschichte, auch bei falscher Entscheidung.
Die Punktwahrscheinlichkeit bleibt für diesen Vergleich außen vor.

Primär prüfen wir eine Zunahme von mindestens 0,03 bei der
Farbwahrscheinlichkeit und 14 gewonnene Grundgraphen gegenüber dem
Mittel der vier Vertauschungen. Die übrigen Eingriffe sind diagnostisch.
Die Aufgabe erfordert zwei aufeinanderfolgende Hinweise und hat fünf
Wörter einschließlich Punkt. Auch sehr viele richtige Antworten wären
kein Nachweis langer inhaltlicher Abhängigkeiten oder Sprachqualität.
