# Die Stärke positiver Signale verändert die Textvorhersage

Auf acht neuen Graphen verbessert die Steigung 2 anstelle von
0,5 die Vorhersage auf allen vier bekannten Prüfbüchern um
durchschnittlich **0,025924 Nats**. Das entspricht 1.537
zusätzlichen Treffern bei 360.448 Entscheidungen über alle Graphen.
Der Gewinn betrifft kurze Textblöcke mit 135 direkt verdrahteten
Ein- und Ausgängen. Ob dadurch fernere Hinweise nutzbar werden,
bleibt offen.

## Wodurch entsteht der Unterschied?

Das [Protokoll](direct-local-response-protocol.md) hält die lokale
Partnerwahl, die Zeitpunkte der Kontaktbildung und die Anfangsstärken
innerhalb jedes Graphen fest. Die ersten 28.160 Trainingsziele dienen
der lokalen Bildung bei g = 0,5. Alle 10.691 neuen Ausgangskontakte
starten danach bei Gewicht null. In den restlichen 944 Fenstern
mit 332.288 Zielen und bei der Auswertung wirkt auf die sendende
Aktivität x die Funktion x σ(g x), sofern σ(g x) die festgelegte
Schwelle erreicht. Im gesperrten Bereich sendet die Zelle null.
Die Änderung wirkt somit auf das gemeinsame Lernen und auf den
laufenden Betrieb. Der Versuch trennt diese zwei Wirkungen nicht.

Die Tabelle zeigt den mittleren Validierungsverlust nach 1.024
Fenstern auf drei Graphen und drei Büchern. Die Spalten geben
die nominelle Mindestaktivität an.

| g | 0 | 0,008 | 0,032 | 0,125 |
|---:|---:|---:|---:|---:|
| 0,125 | 3,235259 | 3,235569 | 3,237454 | 4,511460 |
| 0,5 | 3,220972 | 3,223474 | 3,224582 | 4,489061 |
| 1,25 | 3,203918 | 3,204841 | 3,206777 | 3,395657 |
| 2 | **3,192079** | 3,192439 | 3,194822 | 3,300475 |

Bei g = 0,5 sinkt die Trefferquote durch die höchste Sperre von
19,02 auf 4,73 %. Bei g = 2 hat die Schwelle 0,008 die meisten
Treffer, 10.055 gegenüber 10.031. Für die Auswahl zählt die NLL.
Der Sieger mit nomineller Schwelle null gewinnt auf den drei
Graphen 0,025671, 0,031402 und 0,029606 Nats.

## Bestätigung auf 16432 bis 16439

| g | NLL | Treffer | Top 1 | NLL ohne kurzfristiges Schreiben |
|---:|---:|---:|---:|---:|
| 0,5 | 3,258119 | 68.845 | 19,100 % | 3,258076 |
| 2 | 3,232195 | 70.382 | 19,526 % | 3,232028 |

Der Vorteil beträgt je Graph zwischen 0,021611 und 0,029252
Nats. Für pg1497, pg3207, pg1232 und pg5827 beträgt er
0,022420, 0,027144, 0,017967 und 0,036167. Alle drei Bedingungen
der Bestätigung sind erfüllt. Die Bücher wurden bereits bei
[früheren Vergleichen](direct-local-positive.md) verwendet.
Das dort gemessene Trigramm bleibt mit 2,921505 Nats überlegen.
Für die kurzfristige synaptische Spur ergibt sich hier kein
messbarer Vorteil beim Test. [Weiter untersucht](direct-local-cell-protocol.md)
werden größere Steigungen und individuell lernende Zellen.

## Reproduktion und Ressourcen

~~~sh
python3 -B docs/benchmarks/tools/direct_local_response.py
python3 -B docs/benchmarks/tools/direct_local_response.py --books BUECHER --export-dir AUSWAHL
python3 -B docs/benchmarks/tools/direct_local_response.py --books BUECHER --selection AUSWAHL --export-dir PRUEFUNG
~~~

[Auswahl](direct-local-response/selection/) und
[Bestätigung](direct-local-response/confirmation/) enthalten
Verläufe, lokale Entwicklungspläne, anfängliche Kontaktbelegungen
und Prüfsummen. Der Auswerter prüft jeden Kontakt, die anfänglich
gleichförmige Vorhersage, alle Zwischenstände und Ressourcen.
Innerhalb jeder Serie lief eine feste ausführbare Datei. Zwischen
beiden änderte sich deren Prüfsumme während der Ergänzung der
[Zustandsdiagnostik](direct-local-history.md).

Die elf CPU-Prozesse der lokalen Wahl benötigten summiert 193,45 s
bei maximal 49.292 KiB RSS. Auf die 48 und 16 Trainingsprozesse mit
CUDA entfielen summiert 1.657,82 und 588,67 s bei maximal 292.776
KiB RSS und beobachteten 170 MiB GPU-Speicher pro Prozess.
Das Abtastintervall von 500 ms kann Spitzen übersehen. Auf den
acht Bestätigungsgraphen dauerte das gemeinsame Training im Mittel
32,85 s bei g = 0,5 und 33,01 s bei g = 2.
