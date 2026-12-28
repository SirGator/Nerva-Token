# Kontakttyp und wirksamer Strom bei der Vorhersage

Die [Wahl der I-Quellen vor dem Training](direct-local-polarity-books.md)
brachte im Mittel 0,00146 Nats. Nach dem Training erhöht das Sperren
der I-Projektion den Verlust auf acht von acht lokal gebildeten Graphen
und auf allen vier ausgewerteten Büchern. Ein Teil der Wirkung kommt
von positiven Strömen an I-Kontakten.

## Gleiche Vergangenheit, veränderte Entscheidung

Wir folgen dem [vorab festgelegten Verfahren](direct-local-current-protocol.md).
Im letzten von vier Schritten gilt pro Kontakt mit Quellaktivität x,
vorzeichenbehafteter Amplitude w, weicher Übertragung g und schneller Spur s
die Stromgleichung I = g w (1 + s) x. Wir summieren vor der Aktivierung
der jeweiligen Ausgabezelle, behalten ihre bisherige Aktivität und die
trainierten Zellparameter bei und lesen direkt ihre neue Aktivität bei
Temperatur 0,02. Nur der unveränderte Schritt führt die Trajektorie
weiter. Bei der separaten Blocksperre entwickelt sich der Graph
einschließlich seiner Rückkopplungen durchgängig mit gesperrter Projektion.
Die Eingabefolge bleibt gleich. Gemessen wird die Vorhersage des
Folgetokens bei vorgegebenem Text.

Die rekonstruierte vollständige Ausgabe stimmte an allen 36.495.360
Logits mit der CPU-Ausführung überein, größte absolute Abweichung null.
Das sind die Modelle 16418 bis 16425 in drei Varianten, je vier
Prüfbücher mit jedem vierten Block ab Index null, je 22 Entscheidungen
und alle 135 Ausgaben. Die **90.112 Ziele pro Variante** sind eine
Teilmenge der früheren Auswertung. Das ist eine Diagnose an bekannten
Prüfdaten. Es wurde kein Modell nachtrainiert.

| Weggelassen bei lokaler Bildung | NLL | Änderung in Nats | Richtig | Geänderte Gewinner |
|---|---:|---:|---:|---:|
| Nichts | 3,270921 | 0 | 16.747 | 0 |
| I im letzten Schritt | 3,283220 | +0,012299 | 16.541 | 12.652 |
| E positiv | 3,928971 | +0,658050 | 9.562 | 64.074 |
| E negativ | 3,341603 | +0,070682 | 15.300 | 33.421 |
| I positiv | 3,275984 | +0,005063 | 16.564 | 9.934 |
| I negativ | 3,280534 | +0,009613 | 16.725 | 5.678 |
| E negativ und I positiv | 3,349065 | +0,078145 | 14.968 | 34.805 |
| I für den ganzen Block | 3,299694 | +0,028773 | 16.180 | 17.700 |

Die vorgesehenen 0,005 Nats werden für beide I-Sperren übertroffen.
Die Unterschiede reichen pro Graph von 0,00811 bis 0,01467 im
Einzelschritt und 0,02421 bis 0,03891 im Block. Für die vier Bücher
in Reihenfolge pg1497, pg3207, pg1232, pg5827 sind es beim Block
0,02676, 0,02923, 0,02734 und 0,03177 Nats.

## Stromrichtung und Abhängigkeit von der Struktur

| Bildung der Ausgangskontakte | E negativ | I positiv | NLL intakt | Mehrverlust I für einen Schritt | Mehrverlust I im Block |
|---|---:|---:|---:|---:|---:|
| Lokal | 52,43 % | 44,95 % | 3,270921 | 0,012299 | 0,028773 |
| Zufällige Quellen mit gleichem Typ und Empfänger | 47,77 % | 33,04 % | 3,286993 | 0,022579 | 0,106454 |
| Feste Topologie, Nullstart | 46,65 % | 38,92 % | 3,280805 | 0,072490 | 2,124601 |

Die Anteile sind nach absoluter Stromstärke gewichtet, separat für E
und I. Alle 24 Graphen überschreiten die 10-%-Schwelle bei beiden
Typen. Die mittlere Summe der Beträge über alle Ausgänge im letzten
Schritt pro Ziel beträgt beim lokalen Modell 5,930 für E positiv,
6,534 für E negativ, 0,484 für I positiv und 0,593 für I negativ.
Die jeweilige Stromstärke allein erklärt den funktionalen Beitrag
unzureichend. Besonders deutlich ist das bei den beiden E-Richtungen.

Die feste Struktur reagiert auf die Blocksperre besonders empfindlich.
Sie hat auch ein anderes I-Budget und eine andere Trainingshistorie.
Eine akute Sperre verändert das gelernte Gleichgewicht. Ob ein
durchgängig ohne I-Projektion trainiertes System dieselbe Leistung
erreichen kann, bleibt offen. Ein direkter Vergleich mit spikenden
Sensory-Zellen muss deren nichtnegative Impulse berücksichtigen.

## Nachvollziehen

```sh
python3 -B docs/benchmarks/tools/direct_local_current.py
python3 -B docs/benchmarks/tools/direct_local_current.py --export-dir NEU \
  --books BUCHVERZEICHNIS --models VERZEICHNIS_DER_56_MODELLE --jobs 6
```

Der erste Aufruf kontrolliert die [Messwerte](direct-local-current/)
gegen die dokumentierten Modellprüfsummen und die erfassten Kontakte.
Der zweite benötigt die [ursprünglichen Modelle](direct-local-polarity-books.md)
und Textdateien. Die [Strommessung](../../examples/neural_signal/library/current.rs)
läuft auf der CPU. Bei sechs parallelen Aufträgen summieren sich
die 24 Prozesslaufzeiten auf 459,35 s, die CPU-Zeit auf 457,17 s.
Das größte einzelne Prozessmaximum war 54.492 KiB. Die Messung
enthält beide Trajektorien, sämtliche Eingriffe und die Prüfungen.
