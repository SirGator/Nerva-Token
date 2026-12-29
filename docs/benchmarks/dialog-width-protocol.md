# Überträgt der direkte Graph beide Ziffern einer neuen Zahl?

Im [ersten Versuch](dialog-programs.md) erscheint bei einer
zweistelligen Zahl in 251 von 256 Fällen eine der beiden gegebenen
Ziffern. In jedem der 256 Fälle ist der ausgegebene Operand einstellig.

In `width` erhalten 2.688 der 8.064 Beispiele aus `varied` eine
zusätzliche Ziffer. Die Ziffer steht jeweils nach der bisherigen
Ziffer in der Eingabe und im Ziel. Pro Variable, Operator, Ziffer
und Formulierung ist genau eine der drei Rotationen betroffen.
Die geänderte Rotation wechselt systematisch. Die
[Erzeugung](tools/dialog_programs.py) lässt alle 24 zweistelligen
Werte aus dem bisherigen Test für sämtliche Variablen und
Operatoren aus. Die verbleibenden 66 zweistelligen Zahlen erscheinen
je 36 bis 46 Mal pro Epoche. Die SHA-256-Prüfsumme der Trainingsdatei
ist `4c5b5a39aac57cb8649d16b2ba524dd90ee040d98228a8756af9f06f09dd2eda`.

Startgraph 16459, Batchgröße 32, zwölf Epochen, 3.024 Updates
und unveränderte [Trainingsparameter](dialog-programs-protocol.md).
Bei der getrennten Ziffernkodierung kostet die Änderung insgesamt
32.256 zusätzliche Ziele und 64.512 zusätzliche Übergänge. Das
entspricht derselben Zahl an Beispielen mit höherem Tokenaufwand.

Die Entwicklungsziele sind mindestens **192 von 256** richtige
Ausdrücke bei unbekannten zweistelligen Werten und weiterhin jeweils
mindestens **230 von 256** bei neuen Kombinationen und unbekannter
Reihenfolge. Die übrigen beiden Gruppen und der Vergleich zur lokalen
Referenz werden ebenfalls ausgewertet. Das sind bekannte Prüfgruppen.
Dieser Lauf dient der Ursachenanalyse. Die Fähigkeit, dreistellige
Zahlen oder beliebige Programmtexte auszugeben, folgt daraus nicht.

~~~sh
python3 -B docs/benchmarks/tools/dialog_program_runs.py \
  /tmp/width.json.gz train /tmp/width width
~~~
