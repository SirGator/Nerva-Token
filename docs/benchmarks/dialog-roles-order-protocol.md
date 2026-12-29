# Gemeinsame oder getrennte Fehler beim Lernen der Rollenwahl

[Ausgangslage](dialog-roles.md) ist eine korrekte Ausgabe der ersten
Stelle ohne Zusatzreiz. Bei späten Auswahlsignalen bleiben viele
Antworten unabhängig vom Signal. Wir prüfen, ob sich die Reihenfolge
der Beispiele beim Lernen darauf auswirkt.

Für neun Trainingspaare, beide Mechanismen und feste Struktur nutzen
wir weiter dieselben zwölf Beispiele pro Update und dieselben ersten
120 Updates. Pro Runde von drei Updates werden alle 36 Lernbeispiele
genau einmal gesehen. Nur die Gruppierung nach dieser Einleitung ändert sich.

* `mixed` mischt alle Beispiele einzeln wie bisher.
* `cues` hält je beide Zahlen für eine Buchstabenfolge zusammen.
* `square` hält je beide Reihenfolgen und beide Zahlen zusammen.

Jede Folge beginnt im Ruhezustand. Weder der Graph noch der
Optimierer erhält eine Gruppennummer. Die Zielfunktion bleibt die
gewöhnliche Kreuzentropie. Nach 480 Updates vergleichen wir die
drei Anordnungen mit dem bisherigen Budget. Zusätzlich prüfen wir
einen längeren Lauf mit unveränderten ersten 480 Updates und
1.560 weiteren Updates der letzten Phase. Die Verläufe müssen bis
zum Abzweig übereinstimmen. Wir dokumentieren die Resultate für die
bisherigen fünf Starts. Die Lernreihenfolge bleibt eine offene
Entwicklungsfrage. Wir führen einen eigenständigen Replikationsversuch
mit neuen Graphen und einer anderen Aufteilung der Paare durch,
bevor wir einen Vorteil als robust einstufen.

Der nächste mechanistische Vergleich variiert anschließend die
Anordnung der Eingangsverbindungen für Inhalte und Auswahlreize.
Auch bei einem Erfolg ohne diese Gruppierung prüfen wir, ob sie
den Lernerfolg oder die Robustheit verändert.
