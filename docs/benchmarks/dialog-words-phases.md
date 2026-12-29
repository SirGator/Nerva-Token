# Wann sollte das Netz die Lernrate senken?

**Die spätere Stabilisierung hilft, bleibt aber unter der vorab
geforderten Wirkung.** Bei gleicher Zahl und Reihenfolge der Beispiele
steigt die Zahl vollständig gelöster Umkehrungen von 7 auf 95 von 240.
Das ergibt 88 zusätzliche Gruppen. Die [vorab gesetzte Schwelle](dialog-words-phases-protocol.md)
lag bei 96. 15 von 20 neuen Starts verbessern sich, fünf bleiben
gleich, keiner wird schlechter. Weitere 2.399 von 2.400 Gruppen
gelingen. Diese beiden Teilkriterien sind erfüllt.

## Derselbe Namensvergleich mit unterschiedlichen Lernphasen

Bei `AB1|BA2?BA` soll `2.` entstehen. Beim Vertauschen der Werte soll
sich die Antwort ändern. Alle acht Antworten auf die beiden Fragen
bei allen vier Belegungen müssen stimmen. Das Training verwendet
18 andere Namen, beide Leserichtungen eines Namens gehören immer
zum selben Teil. Die 20 neuen Starts 16688 bis 16707 liefern je
zwölf Umkehrungen und 120 weitere Paare neuer Namen.

Der Graph hat 11 Eingangs-, 32 innere und 11 Ausgangszellen, 945
Verbindungen und eine feste Topologie. Ein Takt je Zeichen, zwei
freie Takte vor der ersten Antwort. Die ersten 1.224 Updates üben
nur verschiedene Werte, die übrigen 1.224 alle Belegungen.
Die Spalten für lokales Schreiben vergleichen getrennt trainierte
Graphen bei aktiver bzw. deaktivierter Bildung kurzfristiger Spuren.

| Letztes Update Entwicklung | Letztes Update Stabilisierung | Umkehrungen mit Schreiben / 240 | Ohne / 240 | Weitere mit Schreiben / 2400 | Ohne / 2400 |
|---:|---:|---:|---:|---:|---:|
|612|1224|7|19|2387|2396|
|612|1836|23|48|2396|2397|
|612|2142|31|62|2397|2398|
|1224|1836|95|136|2399|2399|
|1224|2142|111|148|2400|2399|
|1224|2447|110|124|2388|2381|

Mit dem vorab gewählten späteren Wechsel (1.224 und 1.836) gelingen
bei Update 1.224 noch null Umkehrungen, bei 1.836 bereits 66 und
bei 2.448 schließlich 95. Das zeitliche Zusammentreffen mit dem
Wechsel der Lernaufgabe ist eine mögliche Erklärung. Eine zweite
ist die größere Summe der Lernraten. Die Faktoren 1, 0,5 und 0,2
werden unterschiedlich lange angewandt. Bei gleicher Anfangsrate
von 0,005 ändert sich die Summe von 5,814 auf 8,262.

## Längere Übung als unabhängige Wiederholung

Hier umfasst jede Hälfte der Übung 2.448 Updates. Bei gleicher
Startkonfiguration enden Entwicklung und Stabilisierung nach 1.224
und 2.448 Updates.

| Maß | Mit Schreiben | Ohne Schreiben |
|---|---:|---:|
| Umkehrungen vollständig / 240 |179|227|
| Übrige Paare vollständig / 2400 |2400|2400|
| Vollständige Paare insgesamt / 2640 |2579|2627|
| Richtige Fortsetzungen / 21120 |21010|21104|
| Starts mit ≥10 Umkehrungen und ≥114 weiteren Paaren / 20 |14|19|

Der sekundäre Vergleich ergibt 48 zusätzliche Umkehrungen ohne
Schreiben bei acht verbesserten und zwölf unveränderten Starts.
Er erfüllt die vorab festgelegten Anforderungen. Auch in der
[ersten Messung](dialog-words-extended.md) waren es 176 gegenüber
228 Umkehrungen. Das Ergebnis gilt für diese kurzen, vollständig
sichtbaren Zeichenfolgen. Die [Eingriffe nach dem Training](dialog-words-extended.md)
prüfen gesondert, was die Spuren bei der Ausgabe selbst beitragen.
Der Vergleich erlaubt keine Aussage, dass synaptische Spuren bei
längeren Kontexten überflüssig sind.

## Nachprüfung

[Alle 280 Lernverläufe und Antworten](dialog-words/phases.json.gz).
Je kurzer Lauf 58.752 Folgen, 117.504 Zielzeichen, 646.272 Übergänge
und 763.776 Takte. Für die langen Läufe jeweils doppelt so viele.
Auf dem Ryzen 9 7900X mit bis zu vier parallelen Läufen insgesamt
3.822,27 CPU-s Training, 453,30 CPU-s Prüfung und 2,50 CPU-s Export.
Maximaler RSS pro Prozess 76.644 KiB.

~~~sh
tools=docs/benchmarks/tools
python3 -B "$tools/dialog_word_phases.py" docs/benchmarks/dialog-words/phases.json.gz
cargo build --release --locked --example neural_dialog --features checkpoint
root=$(mktemp -d)
python3 -B "$tools/dialog_word_phases.py" "$root/phases.gz" \
  --binary target/release/examples/neural_dialog --train "$root/run" --jobs 4
~~~
