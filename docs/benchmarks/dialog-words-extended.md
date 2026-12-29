# Welche Rolle spielen Übungsdauer, Phasen und synaptische Spuren?

Bei längerer Übung werden **176 von 240** neuen Umkehrungspaare
vollständig gelöst, bei halber Dauer 10. Das primäre
[Prüfkriterium](dialog-words-extended-protocol.md) ist erfüllt.
Der Vorteil beträgt 166 Gruppen, 16 von 20 Starts verbessern sich
und alle 2.400 übrigen Gruppen gelingen. Die anderen vier Starts
bleiben bei Umkehrungen gleich. Die zusätzliche Zuverlässigkeitsgrenze
verfehlt die längere Variante mit 13 statt 16 Starts.

Die drei Entwicklungsgraphen hatten zuvor [sämtliche Gruppen](dialog-words-transition.md)
gelöst. Die unabhängige Prüfung liefert eine präzisere Einschätzung.
Sie zeigt auch einen Effekt des Phasenwechsels und einen unerwartet
hohen Wert nach Training ohne kurzfristige Schreibvorgänge.

## Gemeinsame Aufgabe

20 neue Starts 16668 bis 16687. Zwei von zwölf neuen Namen aus sechs
bekannten Zeichen erhalten zwei unabhängig wechselnde Merkmale. Für
`AB1|BA2?AB` lautet die korrekte Antwort `1.`. Die andere Frage
und die drei weiteren Belegungen müssen ebenfalls richtig beantwortet
werden. Beide Namen sind im Training vollständig zurückgehalten.
In den Prüfgruppen sind beide Namensreihenfolgen enthalten. Die
trainierten Gewichte werden vor jeder Messung eingefroren.

Ein Block enthält 1.224 Updates zu je 24 Folgen. X enthält nur
verschiedene Merkmale, U alle Belegungen. Die Gleichheit der
Trainingsblöcke zwischen den Varianten wird geprüft. Standardmäßig
ein Takt pro Zeichen und zwei freie Takte vor der ersten Antwort.
Die Architektur bleibt bei 54 Zellen und 945 Synapsen mit festen
direkten Eingabe- und Ausgabeports. Zur Zuverlässigkeit müssen
mindestens 10/12 Umkehrungen und 114/120 andere Namenspaare eines
Starts vollständig gelingen.

| Variante | Übung | Geübt / 6120 | Neu richtig / 21120 | Neu vollständig / 2640 | Umkehrung / 240 | Übrige / 2400 | Zuverlässig / 20 |
|---|---|---:|---:|---:|---:|---:|---:|
| A |XXUU|6024|21002|2576|176|2400|13|
| B |XU|5779|20553|2405|10|2395|0|
| C |XUXU|6018|20980|2567|168|2399|13|
| D |Batches aus A gemischt|4770|19906|1922|20|1902|0|
| E |XXUU, zwei Takte und ein freier Takt|5313|19940|1966|2|1964|0|
| F |XXUU, Schreibstärke null|6110|21108|2628|228|2400|18|
| G |XXUU, ohne Zellupdate-Gate|2061|17233|547|14|533|0|

## Was ist bei gleich vielen Beispielen möglich?

Nach 612 Updates sind die Prüfsummen der exportierten Graphen A,
B und C je Start gleich. B und C haben bis Update 2.448 dieselben
Trainingsfolgen in derselben Reihenfolge. Die längere Gesamtplanung
von C verschiebt jedoch die Grenzen zwischen den Phasen. B wechselt
nach 612 und 1.224 Updates, C nach 1.224 und 2.448. Die Faktoren
für die Lernrate sind 1, 0,5 und 0,2. Der Test bei gleichem Präfix
erfasst den Einfluss dieses Zeitplans einschließlich der kumulierten
Schrittweite.

| Stand | Umkehrung / 240 | Übrige / 2400 |
|---|---:|---:|
| B nach 2448 |10|2395|
| C nach 2448 |122|2398|
| C nach 3672 |165|1483|
| C nach 4896 |168|2399|
| A nach 3672 |150|2400|
| A nach 4896 |176|2400|

Bereits nach 2.448 Updates hat C in 14 Starts mehr vollständige
Umkehrungsgruppen als B, sechs bleiben gleich. Die erneute reine
Übung verschiedener Eigenschaften in C geht mit einem zeitweiligen
Einbruch bei den übrigen Namen einher. Der [Anschlussversuch](dialog-words-phases-protocol.md)
verändert die Phasengrenzen bei gleichem Datenumfang.

## Ist die Ursache das Schreiben während der Ausgabe?

Wir führen **dieselben** eingefrorenen Graphen aus A und F bei vier
Schreibstärken erneut aus. Ausgetauscht wird nur der Skalierungsfaktor
der lokalen Regel für die gesamte Verarbeitung jeder Frage. Die
Vorgeschichte wird mit dieser Einstellung vom Anfangszustand
durchlaufen. Alle ursprünglichen Antworten werden bei der jeweils
gespeicherten Stärke exakt reproduziert. Die folgende Tabelle zeigt
den Endstand. Veränderte, verlorene und gewonnene Antworten beziehen
sich auf die ursprüngliche Stärke desselben Graphen.

| Training | Messung | Neue Gruppen / 2640 | Umkehrung / 240 | Verändert / 21120 | Verloren | Gewonnen |
|---:|---:|---:|---:|---:|---:|---:|
|0,65|0|2577|177|10|3|7|
|0,65|0,325|2577|177|3|1|2|
|0,65|0,65|2576|176|0|0|0|
|0,65|1|2575|175|1|1|0|
|0|0|2628|228|0|0|0|
|0|0,325|2626|226|2|2|0|
|0|0,65|2626|226|2|2|0|
|0|1|2629|229|6|3|3|

Die Differenz zwischen A und F beträgt 52 Umkehrungen. Das
nachträgliche Abschalten des Schreibens in A erklärt davon nur
eine zusätzliche vollständige Gruppe. Die unterschiedliche
Entwicklung während des Trainings ist damit die naheliegende
Ursache des größeren Unterschieds in dieser Stichprobe. Nur acht
Starts lösen in F mehr Umkehrungen als in A, drei weniger und neun
gleich viele. Der Effekt wird getrennt nachgeprüft. Daraus folgt
keine Empfehlung, die kurzfristigen Spuren in längeren
Sprachaufgaben zu entfernen.

## Ressourcen und Nachprüfung

[Trainingsverläufe und Antworten](dialog-words/extended.json.gz)
für 140 Läufe. Je längerem Lauf 117.504 Folgen, 235.008 Zielzeichen,
1.292.544 Übergänge und 1.527.552 Takte, bei E 2.702.592 Takte.
B verwendet jeweils die Hälfte der Zahlen aus A. Insgesamt
3.529,00 CPU-s für das Training, 431,87 CPU-s für die Ausgabe und
2,12 CPU-s für den Export. Höchster RSS 81.856 KiB je Prozess.
Bis zu fünf parallele Prozesse auf dem Ryzen 9 7900X.

Die [320 erneuten Messungen](dialog-words/trace-swap.json.gz)
bei Update 3.672 und 4.896 benötigten 126,79 weitere CPU-s und
höchstens 46.948 KiB RSS je Prozess bei vier parallelen Prozessen.

~~~sh
tools=docs/benchmarks/tools
d=docs/benchmarks/dialog-words
python3 -B "$tools/dialog_word_extended.py" "$d/extended.json.gz"
python3 -B "$tools/dialog_word_trace_swap.py" "$d/extended.json.gz" "$d/trace-swap.json.gz"
python3 -B -m unittest discover -s "$tools" -p test_dialog_word_transition.py
cargo build --release --locked --example neural_dialog --features checkpoint
root=$(mktemp -d)
bin=target/release/examples/neural_dialog
python3 -B "$tools/dialog_word_extended.py" "$root/extended.gz" \
  --binary "$bin" --train "$root/run" --jobs 5
python3 -B "$tools/dialog_word_trace_swap.py" "$root/extended.gz" "$root/swap.gz" \
  --binary "$bin" --root "$root/run"
~~~

Die [unabhängige Wiederholung mit 20 weiteren Starts](dialog-words-phases.md)
untersucht auch den Zeitpunkt der Stabilisierung bei gleicher Übungsdauer.
