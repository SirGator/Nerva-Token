# Signalstärke und Kontext im direkten Buchmodell

Die beste der elf Alternativen erreichte auf der Validierung den
Verlust 3,25988 bei 3,26930 in der Referenz. Die Differenz von
0,00942 Nats liegt unter der [vorab festgelegten Grenze von
0,02](direct-drive-protocol.md). Diese Studie endet deshalb nach
der Auswahl auf dem Graphen mit Start 14821. Die Auswahl ist keine
Bestätigung auf neuen Büchern oder unabhängigen Graphen.

## Vorhersage auf pg12, pg45 und pg36

Alle Läufe sahen dieselben 16.384 Trainingsblöcke aus acht Büchern
in derselben Reihenfolge mit je vier Blöcken pro Update. Die Tabelle
enthält den mittleren Verlust in Nats pro Token und die Anzahl der
Treffer unter 16.896 Entscheidungen über alle 135 Ausgänge. Der
Eingangsfaktor multipliziert die Anfangsgewichte der Verbindungen
aus den Eingabezellen.

| Schritte | Temperatur | Referenzstärke, NLL | Treffer | Vierfache Stärke, NLL | Treffer |
|---:|---:|---:|---:|---:|---:|
| 4 | 0,02 | 3,269298 | 2.974 | 3,613170 | 2.216 |
| 4 | 0,08 | 3,310205 | 3.002 | 3,259880 | 3.001 |
| 4 | 0,16 | 3,405907 | 2.869 | 3,270326 | 3.018 |
| 3 | 0,02 | 3,276795 | 3.026 | 4,485381 | 124 |
| 3 | 0,08 | 3,382925 | 2.956 | 3,268418 | 3.166 |
| 3 | 0,16 | 3,577288 | 2.707 | 3,304917 | 3.027 |

Bei Temperatur 0,02 und drei Schritten verschlechtert die höhere
Anfangsstärke die Trefferzahl besonders deutlich. Mit vierfacher
Stärke und 0,08 liefert die kürzere Folge die meisten Treffer, die
längere den geringsten Verlust. Die Erhöhung der Anfangsgewichte
verändert zugleich die Obergrenze für die Summe der eingehenden
Gewichte pro Zelle von 9,855 auf 26,797. Eine isolierte Aussage
über die Ursache der Änderung ist damit nicht möglich.

## Wirkung von Vorgeschichte und jüngstem Token

Wir [kreuzen](direct-interaction.md) frühere Verläufe mit dem jeweils
letzten Eingabetoken und entfernen für die Auswertung die nichtadditive
Komponente der Antwort. Der Anteil bezieht sich auf die Variation
der zentrierten Vorhersagewerte, gemessen auf allen Kreuzungen.
Verlust und Treffer zählen nur die 2.304 tatsächlich im Text
vorkommenden Kombinationen. Ein positiver Vorteil bedeutet, dass
die volle Antwort den Verlust gegenüber ihrer eigenen additiven
Näherung senkt. Der Wechsel zählt unterschiedliche Erstplatzierte.

| Einstellung | Schreiben | Anteil | Vorteil in Nats | Wechsel | Treffer voll / additiv |
|---|---|---:|---:|---:|---:|
| 4, 0,02, einfach | an | 0,00555 % | 0,000119 | 33 | 395 / 397 |
| 4, 0,02, einfach | aus | 0,00527 % | 0,000069 | 31 | 395 / 397 |
| 4, 0,08, vierfach | an | 0,08916 % | 0,003640 | 137 | 396 / 397 |
| 4, 0,08, vierfach | aus | 0,07422 % | 0,004155 | 148 | 386 / 391 |

Der gemessene Anteil steigt rund um den Faktor 16. Der Gewinn im
Verlust bleibt klein. Auch bei deaktivierten Schreibvorgängen
bleibt ein großer Teil der Wechselwirkung messbar. Die
[nächste Messung](direct-routing-protocol.md) verändert deshalb die
Kennlinie der synaptischen Übertragung bei gleichem Anfangsgewicht.

## Ressourcen und Reproduktion

Die zwölf CPU-Prozesse benötigten zusammen 9.294,34 s bei bis zu
50.060 KiB je Prozess. Jedes eingefrorene Modell belegt 1.984.625 Bytes.
Die separaten vier Prozesse für die Kreuzungen benötigten zusammen
250,68 s und bis zu 49.524 KiB. Zeitangaben enthalten die Auswertung.
Parallel liefen andere Versuche.

[Trainingsverläufe](direct-drive/results.tsv) ·
[Kreuzungen](direct-drive/interaction/results.tsv) ·
[Zusammenfassung](direct-drive/interaction/summary.tsv)

~~~bash
python3 -B docs/benchmarks/tools/direct_drive.py --report docs/benchmarks/direct-drive
python3 -B docs/benchmarks/tools/direct_cell_interaction.py drive docs/benchmarks/direct-drive --report docs/benchmarks/direct-drive/interaction
python3 -B docs/benchmarks/tools/direct_drive.py --jobs 4 --export-dir "$NEUE_MODELLE"
python3 -B docs/benchmarks/tools/direct_cell_interaction.py drive "$NEUE_MESSUNG" --models "$NEUE_MODELLE"
~~~

Der Trainingslauf gibt das temporäre Verzeichnis der neuen Messung aus.
Beim Prüfen neuer Archive wird die Prüfsumme mit der zugehörigen
Trainingsmessung verglichen.
