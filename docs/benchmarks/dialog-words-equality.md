# Die Reihenfolge zweier Buchstaben erkennen

**224 von 240 neuen Namen werden in allen zwölf Vergleichen korrekt
beurteilt**, wenn das Netz zuerst Umkehrungen übt. Durchmischt man
dieselben Trainingsblöcke, gelingt das bei 1 von 240. Der Unterschied
tritt bei 19 von 20 neuen Startgraphen auf. Ein Start bleibt gleich.
Das Ergebnis erfüllt die beiden [vorab veröffentlichten Kriterien](dialog-words-order-protocol.md)
für die Differenz und die Zahl der verbesserten Starts. Auch die
zusätzliche Anforderung an die Zuverlässigkeit wird erreicht.

Eine solche Unterscheidung ist für den Umgang mit unbekannten Wörtern
interessant. Die Aufgabe erfordert keine Information über deren
Bedeutung. [Eine Eigenschaft aus dem Kontext zu verwenden](dialog-words-names.md)
stellt zusätzliche Anforderungen.

## Was wird verlangt?

Jeder Start hat 18 geübte und zwölf vollständig zurückgehaltene Namen
aus sechs bekannten Buchstaben. Beide Richtungen einer Buchstabenfolge
gehören zum selben Teil. Wir fragen jeden neuen Namen gegen alle zwölf
neuen Namen ab. Für `AB?AB` soll der direkte neuronale Graph `1.`
ausgeben, für `AB?BA` und `AB?AC` jeweils `2.`. Die Frage enthält
nur die fünf Zeichen. Alle elf Ausgabezellen konkurrieren bei beiden
Schritten. Der erste gewählte Reiz wird wieder eingegeben. Der Prüfer
vergleicht die zwei frei erzeugten Zeichen mit der Vorgabe.

Die 132 ungleichen Vergleiche je Start überwiegen gegenüber zwölf
gleichen. Wer immer `2.` ausgibt, bekäme bei einer einfachen Trefferquote
bereits 91,7 Prozent. Daher muss für einen **vollständigen Namen** auch
die Gleichheit erkannt werden, zusätzlich zu allen elf Unterschieden.
Für jeden einzelnen Kontrast verlangen wir die richtige positive und
negative Antwort desselben Namens. Kein Vergleich mit dem Testteil
geht in den Lernablauf ein.

## Bestätigung an neuen Startgraphen

20 Starts 16608 bis 16627. Die ersten 1.224 Updates vergleichen
identische Folgen mit Umkehrungen. Danach sind die negativen Beispiele
zur Hälfte Umkehrungen und zu je einem Viertel Unterschiede an der
ersten oder zweiten Position. Die Hälfte jedes Batches enthält gleiche
Folgen. Die gemischten Kontrollen permutieren ganze Batches.
Ein Zeichen erhält einen Takt, vor der ersten Antwort folgen zwei
freie Takte. Das optionale Zusatzzeichen ist U+007C. In der Tabelle
bezeichnet `AB` jeweils einen der zwei verglichenen Namen.

| Übung | Geübt vollständig / 360 | Neu vollständig / 240 | Gleich erkannt / 240 | Umkehrung und gleich / 240 | Zuverlässig / 20 |
|---|---:|---:|---:|---:|---:|
| A · Erst Umkehrungen |339|224|240|226|18|
| B · Wie A, gemischt |0|1|106|1|0|
| C · Zusatzzeichen nach AB |342|227|240|228|19|
| D · Wie C, gemischt |3|0|122|0|0|
| E · Zusatzzeichen vor AB |217|132|221|189|9|
| F · Zusatzzeichen zwischen A und B |288|200|239|239|15|

Bei A sind auch 238/240 Kontraste mit gleichem Anfang und 236/240
mit gleichem Ende korrekt. Für die übrigen ungleichen Namen sind
es 1.908/1.920. In der reinen Umkehrübung kam keiner dieser Kontraste
vor. Als zuverlässig gilt hier ein Start mit mindestens 10/12 neuen
und 15/18 geübten vollständigen Namen.

| Variante | 612 Updates | 1.224 | 1.836 | 2.448 |
|---|---:|---:|---:|---:|
| A |0|0|129|224|
| B |0|1|0|1|
| C |1|0|221|227|
| D |0|0|0|0|
| E |0|0|8|132|
| F |0|0|75|200|

Die Messung nach 1.224 Updates zeigt bei A noch keine vollständigen
Namen. Ein Abbruch an dieser Stelle würde das spätere Lernen übersehen.
Das zusätzliche Zeichen nach dem Namen ergibt gegenüber A am Ende
nur drei weitere vollständige Namen in einem einzigen Start, bei
18 Gleichständen und einer Verschlechterung. Die Position beeinflusst
den Verlauf, die höhere Zahl an Rechenschritten allein erklärt den
Erfolg von A gegenüber B nicht.

## Wie die Vorübung ausgewählt wurde

Die folgenden Zahlen stammen aus den drei bereits bekannten
Entwicklungsgraphen 16530 bis 16532. In jeder Spalte stehen die
vollständigen neuen Namen von 36. Ein bzw. zwei Takte je Zeichen
werden mit zwei bzw. einem freien Takt kombiniert.

| Erste Suche | 1 Takt | 2 Takte |
|---|---:|---:|
| Nur Umkehrungen |0|0|
| Alle ungleichen Namen als Gegenbeispiele |0|0|
| Vier Arten von Gegenbeispielen gleich häufig |0|0|
| Erst Umkehrungen, dann alle |16|7|
| Nur gleicher Anfang |0|0|
| Nur gleiches Ende |0|0|

Die erste Zeile löst bei beiden Taktungen 36/36 Umkehrkontraste,
aber 0/36 bei gleichem Anfang und 0/36 bei gleichem Ende. Die zweite
Zeile hat in diesen drei Spalten das umgekehrte Muster. Ein Netz,
das nur auf die Zusammensetzung der Buchstaben achtet, kann bei
Umkehrungen nicht richtig entscheiden. Umgekehrt reicht für die
erste Zeile schon eine Prüfung auf Wiederholung am Fragezeichen.

| Zweite Suche | 1 Takt | 2 Takte |
|---|---:|---:|
| Umkehrungen, dann nahe Gegenbeispiele (`near`) |33|2|
| Nur nahe Gegenbeispiele |0|0|
| Wie `near`, Batches gemischt |0|0|
| Später auch ein Zeichen an anderer Stelle |23|5|
| Später auch Doppelzeichen |22|3|
| Durchweg mit Doppelzeichen |0|0|
| Nahe Gegenbeispiele, dann alle |0|0|
| Vier aufeinanderfolgende Schwierigkeitsstufen |12|7|
| Alle, dann nahe Gegenbeispiele |0|0|
| Wie `near`, Trennzeichen in der Mitte |35|1|
| Wie `near`, Trennzeichen davor |7|2|
| Wie `near`, Trennzeichen danach |36|5|

`near` entspricht der späteren Variante A. Diese explorativen
Ergebnisse haben die Auswahl bestimmt. Die spätere Prüfung misst
die Übertragung auf neue Startzustände und Zeichenpermutationen in
derselben kleinen Testwelt. Beliebige Wortlängen, freie Sprache und
das Behalten dieser Fähigkeit bei anschließendem Training bleiben
eigene Fragen.

## Ressourcen und Wiederholung

54 Neuronen, 945 Verbindungen, 58.752 Beispiele und 117.504 Zielzeichen
pro Lauf. Die Graphen ändern die Gewichte und Zellparameter bei
fester Struktur. A und B haben je 352.512 Übergänge und 470.016
neuronale Takte. C bis F haben je 470.016 Übergänge und 587.520
Takte. Prozessor Ryzen 9 7900X, bis zu sechs parallele Prozesse bei
der Suche und vier bei der Bestätigung. RSS ist der höchste Wert
eines Einzelprozesses.

| Archiv | Graphen | Training CPU-s | Ausgabe CPU-s | Export CPU-s | RSS KiB |
|---|---:|---:|---:|---:|---:|
| [Erste Suche](dialog-words/equality.json.gz) |36|336,70|7,21|0,32|42520|
| [Zweite Suche](dialog-words/eq-lessons.json.gz) |72|642,61|10,51|0,53|98056|
| [Bestätigung](dialog-words/order-check.json.gz) |120|888,71|14,67|0,91|75976|

~~~sh
tools=docs/benchmarks/tools
d=docs/benchmarks/dialog-words
python3 -B "$tools/dialog_word_equality.py" "$d/equality.json.gz"
python3 -B "$tools/dialog_word_equality_lessons.py" "$d/eq-lessons.json.gz"
python3 -B "$tools/dialog_word_order_check.py" "$d/order-check.json.gz"
python3 -B -m unittest discover -s "$tools" -p test_dialog_word_equality.py
cargo build --release --locked --example neural_dialog --features checkpoint
root=$(mktemp -d)
for name in equality equality_lessons order_check
do
  python3 -B "$tools/dialog_word_$name.py" "$root/$name.gz" \
    --train "$root/$name" --binary target/release/examples/neural_dialog
done
~~~
