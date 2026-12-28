# Weiterlernen über das Satzende hinweg

**9.989 von 10.240 frei erzeugten Antwortpaaren** gelingen, wenn
während des Lernens vier Sätze ohne Unterbrechung aufeinanderfolgen.
Mit Neustart vor jedem Trainingssatz sind es bei sonst gleichen
Bedingungen 8.756. Zu frühe Punkte gehen von 1.014 auf 63 zurück.
Der Effekt betrifft die Trainingsgeschichte. Im Test rechnen beide
Graphen durchgehend. Die fünf Zeichen und vier bekannten Aufgaben
erlauben keine Aussage über allgemeine Sprachqualität.

## Kontrollierter Vergleich

Das [Protokoll](direct-local-context-protocol.md) verändert den
Neustart, die zeitliche Verteilung der Eingaben und die Nachwirkung
der Zellen. Die direkte Architektur, die lokale Lernregel und das
Wortbudget bleiben gleich. Die 24 Kombinationen auf sechs Graphen
wählen am Eingang 0,75 und im Inneren 0,50. Die höchste Mindestquote
hat dort die Pause ausschließlich zwischen beiden Hinweisen. Diese
Variante nutzt Wissen über den Versuchsaufbau. Ohne diese Information
liegt die Pause zwischen allen Wörtern vorn. Die Auswahl ist vor den
folgenden Messungen abgeschlossen.

20 weitere Grundgraphen 16032 bis 16051, je zwei entgegengesetzte
Wortbedeutungen. 256 aufeinanderfolgende Aufgaben pro Modell mit je
64 zufällig eingeordneten Beispielen pro Wartezeit.
Jede korrekte Antwort verlangt die richtige Farbe und danach
den Punkt. Alle fünf Ausgänge bleiben frei wählbar. Kein Gleichstand.
Spalten mit Abständen zählen Treffer von jeweils 2.560.
Die Tabelle verwendet `signed` beim Lernen und im Betrieb.

| Verlauf im Training | Pause im Satz | 0 Ticks | 1 | 2 | 4 | Vollständig | Punkt zu früh |
|---|---|---:|---:|---:|---:|---:|---:|
| Neustart | Zwischen allen Wörtern | 1.486 | 2.049 | 2.425 | 2.396 | 8.356 | 1.447 |
| Fortlaufend | Zwischen allen Wörtern | 2.457 | 2.522 | 2.513 | 2.469 | 9.961 | 57 |
| Neustart | Wechselnde Stelle | 1.905 | 2.338 | 2.468 | 2.227 | 8.938 | 743 |
| Fortlaufend | Wechselnde Stelle | 2.543 | 2.558 | 2.539 | 2.269 | 9.909 | 14 |
| Neustart | Nur zwischen Hinweisen | 1.693 | 2.213 | 2.417 | 2.433 | 8.756 | 1.014 |
| Fortlaufend | Nur zwischen Hinweisen | 2.457 | 2.510 | 2.541 | 2.481 | 9.989 | 63 |

Die vorab gewählte Variante gewinnt 1.233 Antworten auf 19 von 20
Grundgraphen und vermeidet mehr als die Hälfte der frühen Punkte.
Auf 11 Graphen gelingen beide Zuordnungen vollständig. Sowohl die
gewählte als auch die beste aufgabenunabhängige Variante übertreffen
95 % bei jedem Abstand und insgesamt. Das Kriterium gilt für die
Summe über die Modelle. Es gilt nicht für jede Initialisierung einzeln.

## Getrennte Kontrollen

Mit der früheren Schreibregel in der Ausbildung und `signed` im
Betrieb gelingen bei der gewählten Taktung sogar 10.026 Antworten,
aber nur 2.415 von 2.560 bei vier Ticks. Mit alter Taktung,
Neustart und früherer Schreibregel sind es bei denselben Zellwerten
8.486. Die bisherige Einstellung der [Pausenstudie](direct-local-delay.md)
mit 0,60 und 0,50 erreicht bei ebenfalls gemischter Reihenfolge der
Trainingssätze 9.397. Ihr gegenüber gewinnt die Wahl 592 Antworten
auf 16 Grundgraphen. Der Vergleich mit unveränderten Zellwerten und
geänderter Vorgeschichte isoliert den Effekt des Neustarts besser.

| Eingriff nur im Test am gewählten Modell | Vollständig / 10.240 |
|---|---:|
| Keiner | 9.989 |
| Kurzzeitspuren nach jedem Tick löschen | 9.989 |
| Neu entstandene E sperren | 58 |
| Neu entstandene I sperren | 8.154 |
| Vier Vertauschungen der I-Quellen | 6.549, 6.508, 5.593, 6.184 |

Die ursprüngliche Zuordnung gewinnt gegen den Mittelwert der
Vertauschungen 3.780,5 Antworten und auf allen 20 Graphen. Beim
Löschen der Spuren verteilen sich die Fehler etwas anders, die
Gesamtsumme bleibt gleich. Das zeigt keinen Vorteil der Spuren im
Test. Der Neustart beim Lernen löscht zusätzlich neuronale Aktivität
und lokale Zeitgeber. Welche Bestandteile der Vorgeschichte für
die Ausbildung zählen, ist dadurch noch offen.

## Aufwand und Reproduktion

Gleiche 16.384 Eingaben und 12.288 lokale Paarungen pro Modell,
73.728 Trainingsschritte bei einer Pausenstelle und 90.112 bei
Pausen an allen Übergängen. Jedes Lernfenster endet nach vier Sätzen.
Das Modell bekommt am Satzübergang keine Lernpaarung, alle vier
Eingaben gehören derselben künstlichen Sprache an.
[Reihenfolgen, Antworten, Kontaktlisten und Prozessdaten](direct-local-context)
umfassen 288 Entwicklungsprozesse mit 1.000,68 CPU-Sekunden
und 19.648 KiB maximalem RSS sowie 360 Prüfprozesse mit
1.322,91 CPU-Sekunden und 20.068 KiB maximalem RSS.

~~~sh
cargo build --locked --release --example neural_signal --features checkpoint
python3 -B docs/benchmarks/tools/direct_local_context.py
python3 -B docs/benchmarks/tools/direct_local_context.py --collect /tmp/new-context --jobs 6
~~~
