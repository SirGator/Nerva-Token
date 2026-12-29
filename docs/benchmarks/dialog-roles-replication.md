# Die Wiederholung bestätigt keinen Gruppierungsvorteil

[Protokoll](dialog-roles-replication-protocol.md) vor den neuen
Läufen. Alle zehn neuen Startgraphen lernen in allen Varianten nach
120 Updates die erste Stelle für 120 von 120 neuen Anordnungen.
Bei der späten Auswahl werden alle Ziele deutlich verfehlt.

| Trainingsgruppe | Eingangsprojektion | bekannte Antworten /360 | neue /240 | beide /120 | alle vier /60 | erste am Ende /120 |
|---|---|---:|---:|---:|---:|---:|
| einzeln | ursprünglich | 355 | 139 | 21 | 3 | 119 |
| je zwei Zahlen | ursprünglich | 360 | 150 | 31 | 5 | 118 |
| alle vier | ursprünglich | 360 | 156 | 37 | 6 | 119 |
| alle vier | gleichmäßig | 360 | 150 | 30 | 3 | 110 |
| alle vier | gruppiert | 360 | 152 | 37 | 7 | 117 |
| alle vier | vertauscht | 360 | 162 | 42 | 12 | 117 |

Bei ursprünglicher Verdrahtung lösen die Vierergruppen in drei von
zehn Starts mehr Paare als die Einzelmischung, insgesamt drei mehr.
Die inhaltlich ausgerichteten Eingänge übertreffen die vertauschten
ebenfalls bei drei Starts, insgesamt lösen sie fünf Paare weniger.
Beide Vergleiche verlangten mindestens acht Verbesserungen und
zwölf zusätzliche vollständige Paare. Kein einzelner Graph erreicht
vier von sechs. Die stärkste Einzelmessung ist drei von sechs bei der
vertauschten Kontrolle. Diese lag beim [ersten Versuch](dialog-roles-regions.md)
hinter den übrigen Varianten. Daraus lässt sich keine überlegene
Verdrahtung ableiten.

## Interventionskontrollen

Die Reihenfolge der Spalten entspricht den sechs Zeilen oben.
Entscheidungen von 240, jeweils vor dem letzten Reiz eingegriffen,
außer beim Deaktivieren aller Schreibvorgänge ab Start.

| Eingriff | einzeln | zwei | vier | gleichmäßig | gruppiert | vertauscht |
|---|---:|---:|---:|---:|---:|---:|
| Spur gelöscht | 139 | 150 | 156 | 150 | 152 | 162 |
| Zellen gelöscht | 40 | 40 | 40 | 40 | 40 | 40 |
| beide gelöscht | 40 | 40 | 40 | 40 | 40 | 40 |
| ohne Schreiben | 139 | 150 | 156 | 150 | 152 | 162 |
| sechs Schritte Pause | 77 | 63 | 57 | 50 | 47 | 59 |
| 24 Schritte Pause | 35 | 42 | 31 | 28 | 33 | 33 |

Keine vollständige Vierergruppe nach einer Pause oder Löschen der
Zellen. Die Zahl korrekt gelöster Vierergruppen bleibt beim Entfernen
der Spuren in allen Bedingungen gleich. Der mittlere gemischte
Logitkontrast ist bei der Gruppierung nach Inhalt und Auswahl
am größten (9,08 gegenüber 8,44 bei vertauschter Gruppierung).
Das allein genügt weiterhin nicht für die vier richtigen Vorzeichen.

## Reproduktion

Die neue Aufgabenaufteilung `AB BD DF FE EC CA` und alle Umkehrungen
haben keine Überschneidung mit dem früheren Prüfsatz. Das Training
startet jeweils neu mit 48 Zellen und 400 Kanten. Pro Modell 24.480
Ziele in 72.000 Eingaben. Die Startstände bis 120 stimmen bei gleicher
Verdrahtung und unterschiedlicher späterer Trainingsanordnung überein.
60 CPU-Läufe einschließlich Auswertung und Export, zusammen 102,23
CPU-Sekunden bei bis zu 50.176 KiB RSS je Prozess. Zusätzliche
25.920 Prüfungen der 240 Exporte über den Generierungsweg, 1,28
CPU-Sekunden und bis zu 51.904 KiB. Alle trafen einen maximalen Wert.

~~~sh
python3 -B docs/benchmarks/tools/dialog_role_replication.py docs/benchmarks/dialog-roles/replication.json.gz
cargo build --locked --release --example neural_dialog --features checkpoint
python3 -B docs/benchmarks/tools/dialog_role_replication.py neu.json.gz --train neue-graphen \
  --binary target/release/examples/neural_dialog
~~~

[Anschlussversuch zu Verarbeitungstakt und Zellparametern](dialog-roles-timing-protocol.md)
