# H99 · Kurze Rückkopplung im Ausgabegraphen

Der gerichtete Ring des [H99-Hauptversuchs](h99-protocol.md)
benötigt mindestens 63 Ticks für einen Weg zurück zur selben
Zelle. Zwischen dem ersten Tiertick und der Vorhersage des
Verbs folgen 35 Zustandsübergänge. Eine Wirkung auf andere
Ausgabezellen ist in dieser Zeit möglich. Für eine unmittelbare
Rückwirkung auf dieselbe Ausgabezelle braucht es kürzere Wege.

Wir wählen je Ausgabezelle einen bereits mit ihr verbundenen
erregenden Vorgänger außerhalb der Ausgabegruppe. Falls eine
passende Gegenkante fehlt, fügen wir sie hinzu. Dadurch kann
die Ausgabe im nächsten Tick ihren Vorgänger beeinflussen
und nach einem weiteren Tick von dessen Zustand beeinflusst
werden. Die Stärke der Gegenkante bleibt während des
Trainings fest. Die ursprünglichen Ringverbindungen bleiben
in allen Varianten aktiv und behalten ihre Lernregeln.

| Arm | Ausgabe | Magnitude der neuen Gegenkanten |
|---|---|---:|
| B-loop | Direkte Zellausgabe | 0,01 |
| B-loop0 | Direkte Zellausgabe | 0 |
| C-loop | Verteilter fester Decoder | 0,01 |
| C-loop0 | Verteilter fester Decoder | 0 |

Die beiden Arme je Ausgabe erhalten dieselben zusätzlichen
Kanten-IDs und dieselbe Kalibrierung aus dem ursprünglichen
Graphen. Alle vier verwenden dieselben drei Initialisierungen,
1.000 Zellen, die bisherige Fast-Dynamik und je 512 gemeinsame
Updates mit vier Geschichten. Das sind 45.056 Zielübergänge
je Lauf. Wir messen dieselben Zielgrößen auf Validierung,
Test und freier Fortsetzung wie im Hauptversuch. Ohne
Rückwirkung prüfen wir gegenüber dem Hauptversuch zusätzlich
die Gleichheit der Ergebnisse an gemeinsamen Trainings-
und Auswertungspunkten. Die zusätzlichen Kanten haben in
diesem Fall ein permanent nullwertiges Gewicht.

Das vorab gewählte Kriterium für einen substanziellen
Vorteil sind mindestens drei zusätzliche vollständige
Testpaare je Seed gegenüber der jeweils nullwertigen
Kontrolle. Gesamt- und Verb-NLL zeigen, ob Effekte außerhalb
dieser Paarmetrik liegen. Das Experiment prüft eine feste
Rückkopplungsstärke in einem kompakten Netz.
