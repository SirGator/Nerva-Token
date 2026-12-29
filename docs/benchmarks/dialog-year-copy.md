# Vierstellige Zahlen nach einer Frage

Bei gleichem Startgraphen und denselben 880 Trainingszahlen hilft
längeres Training. Bei einer geübten Frage nach einem unbekannten
Jahr steigt die Zahl vollständig richtiger Antworten von **64 auf
164 von 220**. Die im [Protokoll](dialog-year-copy-protocol.md)
festgelegte Hürde von 165 ist damit um einen Fall verfehlt. Bei der
einfachen Aufforderung mit der Zahl am Schluss ist die Hürde von
198 erreicht. Das sind Entwicklungswerte nach einem Startgraphen.

## 220 unbekannte Zahlen je Zeile

| Wortfolge | Nur Endposition, 16 Epochen | Gemischt, 16 Epochen | Gemischt, 48 Epochen | Gültige Jahre bei 48 Epochen |
|---|---:|---:|---:|---:|
| Zahl am Ende |206|139|206|220|
| Punkt hinter der Zahl |0|142|193|220|
| Weiterer Satz |0|73|175|220|
| Frage nach dem Jahr |0|64|164|220|
| Neue Formulierung |0|24|66|220|
| Zwei zusätzliche Sätze vor der Frage |0|13|25|211|

Alle Antworten in der Tabelle enden von selbst. Beim Training nur
auf die Endposition folgt in allen fünf anderen Formulierungen
sofort der Stopp. Dabei ändern sich zugleich Wortlaut, Tokenisierung
und Abstand. Die Leistungsdifferenz lässt sich daher keiner dieser
Änderungen allein zuschreiben.

Im gemischten Training ist die Eingabefolge mit Frage einschließlich
Antwortmarker 27 Tokens lang. In der langen Version steigt sie auf
45 Tokens. Diese beiden Fälle unterscheiden sich nur um die zweimalige
Einfügung von „Es war das Jahr.“. Die Zahlen sind jeweils dieselben.
Auch nach dem längeren Training sinkt die Leistung um 139 Fälle.

## Wo die Ziffern verloren gehen

Beim letzten gemischten Stand stimmen in der Frageform jeweils
220, 204, 183 und 173 der 220 Ziffern von links nach rechts.
Nach den beiden zusätzlichen Sätzen sind es 209, 126, 80 und 78.
Die erste Stelle ist besonders einfach. 200 der 220 unbekannten
Zahlen beginnen mit einer Eins. Bei den entsprechenden 220 bereits
trainierten Zahlen erreichen die beiden gemischten Läufe in der
Frageform 61 und 186 vollständig richtige Antworten. Die kleine
Differenz im ersten Lauf und die späteren Fehler bei bekannten
Zahlen sprechen für ein Problem, das auch innerhalb des
Trainingswortschatzes auftritt.

Keine Frage enthält mehrere Zahlen. Der Versuch misst die Übertragung
einer einzelnen, eindeutig sichtbaren Zahl. Die Zuordnung einer
Jahreszahl zum richtigen Ereignis in einem natürlichen Absatz
verlangt weitere Fähigkeiten.

## Ressourcen

| Graph und Rohdaten | Updates | Übergänge | Ziele | Zellen / Kanten | Training s | Max. RSS KiB | GPU-Stichprobe MiB | Auswertung s / RSS KiB |
|---|---:|---:|---:|---|---:|---:|---:|---|
| [Endposition](dialog-year-copy/end.json.gz) |1760|1126400|281600|730 / 26795|73,68|305800|202|4,84 / 283508|
| [Gemischt](dialog-year-copy/mixed.json.gz) |1760|1295360|281600|800 / 29770|97,26|320948|234|3,79 / 287260|
| [Gemischt, länger](dialog-year-copy/mixed-long.json.gz) |5280|3886080|844800|800 / 29770|289,22|319640|266|3,79 / 284268|

Jeder Lauf enthält alle drei Lernphasen. Der längere Lauf beginnt
wieder am Start. Die Strukturentwicklung ändert sich durch die
Phasendauer. Das letzte Verlustfenster der drei Läufe beträgt in
Tabellenreihenfolge 0,024100, 0,317805 und 0,067242 pro Ziel.
Die ersten beiden Messungen haben unterschiedliche Portzahlen.
Alle Läufe mit `neural_dialog` aus `ae736de` und Framework `8818f9e`.
Die RTX 3060 wird auch für den Desktop genutzt. Beim längeren
Training liefen zeitweise CPU-Diagnosen und kurze CUDA-Tests.

~~~sh
for graph in end mixed mixed-long
do
  python3 -B docs/benchmarks/tools/dialog_year_copy.py \
    "docs/benchmarks/dialog-year-copy/$graph.json.gz"
done
~~~

Der [Vergleich der Trainingsreihenfolge](dialog-year-order.md)
verwendet 48 Epochen und hält die Häufigkeit jeder Zeile konstant.
