# Die Entwicklung der Schaltung und ihre Parameter tragen beide bei

Die [Satzgeschichte beim Lernen](direct-local-boundary.md) beeinflusst,
welche Kontakte entstehen und wie sich ihre Gewichte entwickeln.
Bei einer Übernahme der gewachsenen Verbindungen ohne deren Gewichte
bleibt ein messbarer Teil des Vorteils erhalten.

[Vorab festgelegter Eingriff](direct-local-imprint-protocol.md). F steht
für die fortlaufende Ausbildung über vier Sätze, R für den Neustart
vor jedem Satz. Je Empfänger kopieren wir nur die Identität der Prä-
und Postsynapse zum tatsächlichen Zeitpunkt der Entstehung. Anfangsgewicht
null. Der Empfänger führt auf dem eigenen Graphen alle Lernschritte
durch. Er bekommt zu keinem Zeitpunkt die Antworten des Spendernetzes.

| Wahl der Quellen | Lernen der Gewichte und Zellströme | Vollständige Folgen / 10.240 | Frühe Punkte | E / I gebildet |
|---|---|---:|---:|---:|
| F | F | 9.636 | 152 | 2.475 / 725 |
| R | R | 7.893 | 1.763 | 1.916 / 1.284 |
| F | R | 9.004 | 181 | 2.475 / 725 |
| R | F | 9.124 | 322 | 1.916 / 1.284 |
| Zufall wie F | F | 1.952 | 3.619 | 2.475 / 725 |
| Zufall wie F | R | 2.203 | 4.043 | 2.475 / 725 |

## Was sich trennen lässt

Das [Protokoll](direct-local-imprint-protocol.md) mittelt jeden
Unterschied über beide Einstellungen des jeweils anderen Faktors.
Die Intervalle sind deskriptive 95-%-Perzentilintervalle über 10.000
gepaarte Ziehungen ganzer Grundgraphen mit beiden Wörterbüchern.

| Kontrast | Zusätzliche Folgen | Positive Graphen / 20 | Prozentpunkte mit Intervall |
|---|---:|---:|---:|
| Wahl der Quellen | 811,5 | 17 | 7,92 [4,79 bis 11,24] |
| Parameteranpassung | 931,5 | 18 | 9,10 [6,27 bis 12,00] |
| Beide gemeinsam, FF gegen RR | 1.743 | 17 | 17,02 [12,56 bis 21,27] |
| Wechselwirkung | −599 | 4 | −5,85 [−11,37 bis 0,40] |

Beide mittleren Beiträge erreichen die gesetzte Schwelle. Ihre Summe
ergibt rechnerisch den Gesamtgewinn. Die halben Treffer entstehen bei
der Mittelung. Für einen festen Anteil jedes Mechanismus an einzelnen
Entscheidungen liefert diese Zerlegung keinen Beleg. Bei fortlaufender
Gewichtsentwicklung verschafft die passende Quellwahl 512 weitere
Treffer auf nur zwölf Graphen, bei Neustarts 1.111 auf 17 Graphen.
Beide Mechanismen können sich teilweise gegenseitig ausgleichen.
Die Unsicherheit der Wechselwirkung umfasst auch null.

Bei gleicher Vorzeichenfolge, gleichem Ziel und gleicher Zeit gewinnt
die lokale Quellwahl gegen die Zufallsauswahl 7.684 beziehungsweise
6.801 vollständige Folgen, jeweils auf allen 20 Graphen. Diese
Kontrolle ändert erregende und hemmende Quellen gemeinsam. Die
[Sperrungen und Vertauschungen nur der hemmenden Eingänge](direct-local-stories.md)
bilden einen eigenen Test.

## Grenze und Reproduktion

Die Qualität schwankt zwischen Graphstichproben. Diesmal liegt FF
insgesamt bei 94,10 %, ohne Pause bei 2.305 von 2.560. Die lokale
Regel hat die Aufgabe auf diesen neuen 20 Grundgraphen weiter
verbessert, verfehlt aber wieder die geforderten 95 %. Die
Zellpolaritäten und das innere Ausgangsnetz sind vorgegeben.
Selbst organisiert werden die Eingänge der Ausgabezellen.

[Geburten je Zeitschritt, Kontakte, Ausgaben und Prozessdaten](direct-local-imprint).
40 Prozesse mit je sechs Modellen, 919,015 CPU-Sekunden und höchstens
19.824 KiB RSS je Prozess. Der Prüfer gleicht die 32 Gelegenheiten
zur Bildung je Empfänger mit den tatsächlichen Kanten und Vorzeichen ab.

~~~sh
cargo build --locked --release --example neural_signal --features checkpoint
python3 -B docs/benchmarks/tools/direct_local_imprint.py
python3 -B docs/benchmarks/tools/direct_local_imprint.py --collect /tmp/new-imprint --jobs 6
~~~
