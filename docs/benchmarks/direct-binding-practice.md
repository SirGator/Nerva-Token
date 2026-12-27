# Übungsdauer und Reihenfolge bei zwei Orten

Dieselben Trainingssätze in längeren Blöcken zu ordnen, verändert auch die Antworten für neue Tierkombinationen. Auf Graph 14701 erreicht die beste Folge **32/48** vollständige Fragepaare in der Validierung. Die durchgehend gemischte Folge erreicht **4/48**. Die [festgelegte Grenze](direct-binding-practice-protocol.md) für die Bestätigung liegt bei 34. Der Test bleibt geschlossen.

| Erste 108 Durchgänge | Trainingspaare / 168 | Ohne neue Spuren¹ | Neue Fragepaare / 48 | Einzelantworten / 96 | Beide Ortsfolgen und Fragen / 24 | Verb-NLL |
|---|---:|---:|---:|---:|---:|---:|
| mixed | 14 | 17 | 4 | 51 | 0 | 0,467 |
| gate | 164 | 54 | 21 | 64 | 4 | 0,554 |
| brook | 168 | 110 | 31 | 76 | 10 | 0,362 |
| blocks | 168 | 88 | 32 | 78 | 13 | 0,354 |
| alternate | 99 | 48 | 15 | 62 | 4 | 0,470 |
| fade | 153 | 95 | 23 | 69 | 6 | 0,383 |

¹ Dieselben 168 bekannten Paare in einem eigenen Durchgang mit deaktivierten synaptischen Schreibvorgängen. Die Treffer können andere Fälle betreffen.

Bei mixed, blocks und alternate tritt **jeder einzelne Satz 216-mal** auf. Auch die beiden zu erzeugenden Tierlaute sind in jedem Beispiel jedes Updates identisch. Bei blocks wurde 54 Durchgänge das Tor zuerst genannt und 54 Durchgänge der Bach. Bei alternate wechselte der zuerst genannte Ort nach jedem Durchgang. Die letzten 108 Durchgänge waren für alle sechs Versuche identisch. Der Unterschied lässt sich auf diesem Startwert daher schon durch die zeitliche Anordnung erzeugen. Die asymmetrischen Bedingungen gate, brook und fade verändern zusätzlich die Häufigkeit der Beispiele.

Bei blocks gelingen nach dem Einschub eines zusätzlichen Satzes null von 168 bekannten Fragepaaren. Auch mit ausgetauschtem Einschub sind es null. Diese Varianten verändern die Länge und können zuvor untrainierte Wörter enthalten. Der Erfolg bleibt auf den geübten Satzbau begrenzt. Die sechs parallelen CPU-Läufe benötigen insgesamt 7.842,16 Prozesslaufsekunden bei maximal 21.896 KiB RSS je Prozess.

[Messungen](direct-binding-practice/results.tsv) · [Freie Fortsetzungen](direct-binding-practice/free.tsv) · [Reihenfolge](../../examples/neural_signal/binding/load/batches.rs)

~~~bash
python3 -B docs/benchmarks/tools/direct_order.py --practice --jobs 6
python3 -B docs/benchmarks/tools/direct_order.py --practice --report docs/benchmarks/direct-binding-practice
~~~
