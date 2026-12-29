# Was unterscheidet der Graph vor der Frage noch?

Die [Versuche mit zwei Namen](dialog-words-names.md) zeigen bei vertauschter
Buchstabenfolge große Schwierigkeiten. Wir nehmen zwei Verläufe, bei denen
die Eigenschaftsfolge gleich bleibt und **nur die Namen die Plätze wechseln**.
Beispielsweise führen `EA1|AE2?EA` und `AE1|EA2?EA` zur selben Frage,
aber zu den Antworten `1.` und `2.`. Die Bedingung lässt sich auch für
zwei Namen ohne gemeinsame Buchstaben herstellen.

Die 12 neuen Namen eines Starts liefern 66 ungeordnete Paare. Wir messen
für beide verschiedenen Eigenschaftsfolgen (12 und 21) vor jeder Frage
und danach für beide möglichen Fragen. Die drei Starts 16530 bis 16532
liefern 396 Vergleiche vor der Frage und 792 nach ihr. Ein Vergleich
bezieht sich auf ein Paar von Verläufen. Er ist mit anderen Vergleichen
desselben Graphen statistisch verbunden.

## Entwicklung der Abstände

Wir messen den euklidischen Abstand je Komponente als
`sqrt(sum((x_i-y_i)^2)/n)`. Die Tabelle zeigt den **Median** für die
32 inneren Zellaktivitäten am Ende des Konflikttrainings mit anschließender
Übung aller Belegungen (Variante `contrast`, Update 2448). Takt 4 beendet
den ersten Namen, Takt 8 das Trennzeichen, Takt 16 das Fragezeichen,
Takt 21 die Frage einschließlich des freien Takts. Geprüft wird die
freie Antwort mit Punkt, beide Antworten müssen stimmen.

| Namen | Takt 4 | Takt 8 | Takt 16 | Takt 21 | Gleiches erstes Ausgabezeichen | Beide richtig |
|---|---:|---:|---:|---:|---:|---:|
|Umkehrung|0,02648|0,00697|0,00613|0,00724|61/72|0/72|
|Erstes Zeichen gleich|0,05883|0,09160|0,03977|0,07264|4/72|68/72|
|Letztes Zeichen gleich|0,08889|0,08485|0,05019|0,08276|2/72|70/72|
|Beide Positionen verschieden, ohne Umkehrungen|0,10753|0,12636|0,06326|0,13729|37/576|537/576|

Die letzte Gruppe enthält auch Paare wie `AB` und `BC`. Bei
Umkehrungen sind vor der Abfrage alle 36 Abstände der inneren
Aktivitäten positiv. Für die elf Ausgabezellen beträgt der mediane
Abstand dort 0,00112, für die 945 synaptischen Spuren 0,00212.
Der Test belegt einen messbaren Unterschied. Ob dieser Unterschied
zuverlässig die richtige Eigenschaft erkennen lässt, bleibt offen.
Ein Abstand von null in den gemessenen Komponenten würde seinerseits
keine Gleichheit sämtlicher interner Zustände beweisen.

## Kontrollen

* Nach der Hälfte der Konfliktvariante sind es bei Umkehrungen ebenfalls
  0/72 richtige Antwortpaare. Der Abstand bei Takt 16 beträgt 0,00624.
* Bei einer reinen Positionsaufgabe gelingen am Ende 720/720 Vergleiche
  ohne Umkehrung und 0/72 mit Umkehrung. Hier wechseln auch die geforderten
  Positionsangaben mit der Vertauschung. 57/72 erste Zeichen bleiben gleich.
* Nach rein gemischter Übung (`shuffled`) und nach gleichmäßiger Übung
  aller Belegungen (`normal`) gelingen jeweils 10/72 Umkehrvergleiche,
  bei anderen Namen aber erheblich weniger Vergleiche als bei `contrast`.

Die 15.840 Messungen an 24 eingefrorenen Ständen benötigten 4,543 CPU-s,
maximal 32.896 KiB RSS je Prozess mit bis zu drei parallelen Prozessen.
Die [Messwerte](dialog-words/separation.json.gz) enthalten die Abstände,
die Prüfsummen der Graphen und der Eingaben. Die Antworten stammen
unverändert aus dem [Ausgangsversuch](dialog-words/names.json.gz).
Die Diagnose führt jedes Paar getrennt vom Startzustand aus. Sie hat
keinen Einfluss auf die Generierung und lernt keinen eigenen Lesekopf.

~~~sh
tools=docs/benchmarks/tools
d=docs/benchmarks/dialog-words
python3 -B "$tools/dialog_word_separation.py" "$d/names.json.gz" "$d/separation.json.gz"
python3 -B -m unittest discover -s "$tools" -p test_dialog_word_separation.py
cargo test --release --locked --example neural_dialog --features checkpoint separation::
~~~

Zur Neumessung nach einem eigenen Lauf von `dialog_word_names.py` als
erstes Argument dessen Archiv einsetzen, als zweites einen freien Pfad
und `--binary target/release/examples/neural_dialog --root VERZEICHNIS`
ergänzen. Das Verzeichnis muss die exportierten Epochen desselben Laufs
enthalten.
