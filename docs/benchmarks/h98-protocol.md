# H98 · Gemeinsames Fast-Training nach Kopfanpassung

[H97](h97-head.md) erreicht mit einem vorkonditionierten nativen Kopf auf
festen Fast-Zuständen 28 von 96 vollständigen Testpaaren. H98 prüft, wie
sich dieser Start bei gemeinsamem Training von Kopf, Einbettungen, Kanten
und Zellparametern entwickelt.

## Aufbau

Wir verwenden dieselben drei Seeds, den 1.000er-Fast-Graphen, die 256
Trainingsgeschichten und je 64 Validierungs- und Testgeschichten aus
H97. Der Mischseed 94100 und die gepaarten Minibatches mit vier
Geschichten folgen dem [H97-Paarversuch](h97-paired-protocol.md).
Der Graph behält seine Topologie. Jede Trainingsfolge beginnt mit
leeren Synapsenspuren. Alle Läufe bewerten jede der 22 Zielpositionen
mit der regulären Kreuzentropie über 135 Tokens.

| Arm | Start des Kopfes | Lernratenfaktor im gemeinsamen Training | Updates |
|---|---|---:|---:|
| Random | Initialisierung wie in H97 | 1 | 1.024 |
| Raw | L-BFGS-Fit ohne Vorkonditionierung | 1 | 960 |
| All | Vorkonditionierter L-BFGS-Fit | 1 | 960 |
| All-slow | Derselbe Kopf wie All | 0,1 | 960 |

Alle Modelle werden neu initialisiert. Die ersten beiden Fits aus
[H97](h97-head-protocol.md) mit ungewichteter Kreuzentropie erhalten
pro Seed identische Trainingsmerkmale. Jeder gefittete Start braucht
einen Vorwärtslauf mit 5.632 Zielübergängen aus 256 Geschichten.
15 gemeinsame Epochen mit 960 Updates ergänzen 84.480 Ziele.
Random verarbeitet alle 90.112 Ziele in 16 gemeinsamen Epochen
mit 1.024 Updates. Der Kopf-Fit wiederverwendet die 5.632
Merkmalszeilen in bis zu 300 Iterationen. Die Zahl der Aufrufe der
Zielfunktion, die Fitzeit und die Zeit der gemeinsamen Updates werden
separat erfasst. Gleiche Zahl an Netzwerkübergängen bedeutet
verschiedenen Optimierungsaufwand. Die Fits erhalten ausschließlich
Trainingsziele. Die Test- und Validierungsgeschichten dienen zur
Auswertung.

## Auswertung

Ein vollständiges Paar braucht bei vorgegebenem Präfix in beiden
Geschichten das richtige Verb als höchste Vorhersage. Wir messen
auch Einzelverbtreffer, Gesamt-NLL, Verb-NLL und NLL der übrigen
21 Positionen. Für jeden Lauf betrachten wir die Validierung
bei 0, 1, 4, 16, 64, 256, 512 und 960 gemeinsamen Updates.
Random hat zusätzlich einen Punkt bei 1.024. Der Test erfolgt
am Anfang und am festgelegten Ende. Am Ende testen wir die
gleichen Gewichte zusätzlich mit deaktivierter Schreibung.

Primär vergleichen wir All nach 960 Updates und Random nach
1.024 Updates. Das vorab gesetzte Ziel sind mindestens vier
zusätzliche vollständige Testpaare je Seed bei höchstens
0,03 Nats je Ziel höherer Gesamt-NLL. Für die Erhaltung des
Anfangsvorteils betrachten wir zusätzlich die Änderung je Seed
ab Update null. Eine grobe Erhaltung lässt höchstens zwei
verlorene Paare je Seed bei mindestens 0,05 Nats je Ziel
niedrigerer Gesamt-NLL zu. Raw isoliert die Vorkonditionierung
beim Fit. All-slow ist die explorative Kontrolle für kleinere
Schritte im gemeinsamen Training.
