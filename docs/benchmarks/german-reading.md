# Die beiden Kurzantwortmodelle scheitern am Lesen ganzer Absätze

Die [vorab fixierte Stichprobe](german-reading-protocol.md) aus
[GermanQuAD](https://huggingface.co/datasets/deepset/germanquad)
enthält 72 verschiedene Absätze aus der offiziellen Testmenge. Keine
der beiden NERVA-Varianten trifft auch nur ein Referenzwort. Die
[quantisierte Referenz](assistant-reference.md) trifft **21 von 72**
Antworten exakt. Bei 71 Fragen stimmt mindestens ein Wort überein,
bei 25 der gesamte Wortbestand im Sinne der Wort-F1. Für keine der
drei Messungen ging eine Referenzantwort an das Modell.

| Modell | Exakt /72 | Wort-F1 | Leere Ausgabe | Längenlimit |
|---|---:|---:|---:|---:|
| [NERVA, Basis](german-reading/base.json) |0|0|37|28|
| [NERVA, mit Zellregel](german-reading/mixed.json) |0|0|71|0|
| [Qwen3.8-27B Q4_K_M](german-reading/qwen.json) |21|0,691807|0|0|

Die leeren Antworten der beiden direkten Netze beginnen mit dem
Endsignal. Das Zählen regulärer Stopps als Erfolg würde diesen
Fehler verbergen. Im [Kontrollversuch mit vertrauten Fragen](dialog-history.md)
reichten bereits irrelevante Texte vor den Aufgaben für einen starken
Einbruch. Die [lokale Schreibhemmung](dialog-writes.md) verhindert
dabei zwar das Erreichen der Spurgrenzen, doch Fragen nach Fließtext
bleiben weitgehend ungelöst.

| UTF-8-Bytes des Absatzes | Qwen exakt /24 | Qwen Wort-F1 | NERVA Basis am Limit | NERVA mit Zellregel am Limit |
|---|---:|---:|---:|---:|
| 1–1.000 |6|0,715678|10|0|
| 1.001–2.000 |4|0,693474|10|0|
| 2.001–3.200 |11|0,666270|8|0|

## Aufwand und Aussagekraft

| Modell | Export in Bytes | Eingabetokens | Generierte Tokens | Laufzeit in s | Max. RSS in KiB |
|---|---:|---:|---:|---:|---:|
| Basis |4.537.406|75.146|2.745|106,11|211.476|
| Mit Zellregel |4.537.396|75.146|74|102,97|213.416|
| Qwen Q4_K_M |19.403.678.976|31.216|1.637|1.339,16|29.849.764|

Jeweils CPU, zeitweise parallele Last, bei Qwen zehn Threads und
zwei gleichzeitige Anfragen. Einschließlich Laden und Beenden des
Modellprozesses, ohne die vorherige Dateiprüfung. Das gemessene RSS
enthält auch dateigestützte Seiten. Tokenisierung, Modellgröße,
Trainingsinhalt und Zahl der tatsächlich erzeugten Tokens unterscheiden
sich. Aus diesen Zeiten lässt sich kein Effizienzvorteil bei gleicher
Qualität ableiten.

Die [Auswertung](tools/german_reading.py) wurde mit `replay` für alle
drei Modelle aus den privaten Antworten erneut ausgeführt und stimmte
vollständig mit den hier veröffentlichten Einzelmessungen überein.
Die Dateien enthalten weder Absatz- noch Antworttexte. Die F1-Werte
folgen der im Protokoll beschriebenen eigenen Wortzählung. Der
Versuch erlaubt keine Hochrechnung auf eine vollständige Rangliste
oder auf allgemeine Assistentenqualität.
