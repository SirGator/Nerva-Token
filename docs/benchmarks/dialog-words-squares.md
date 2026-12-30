# Fragen und Definitionen in beiden Richtungen üben

Zwei Buchstaben- oder Silbenfolgen können die gleichen Teile besitzen.
Ob eine Definition zur Frage passt, hängt dann von ihrer Reihenfolge ab.
Hier werden nach einer einfacheren Übung alle vier Kombinationen
je Namenspaar und Tier gezeigt. Bei Wiederholung beider Aufgabentypen
im letzten Drittel bestehen **50 von 144 neuen Namen**. Auf die
einzelnen Starts entfallen **17, 33 und 0**. Der [Prüfplan für 20
weitere Starts](dialog-words-squares-check-protocol.md) hält fest, ab
wann wir diesen Vorteil als reproduzierbar werten.

## Lernmaterial

Alle Varianten verwenden die 72 Trainingsnamen und die 48 in allen
Permutationen zurückgehaltenen Namen aus dem [Silbenversuch](dialog-words-syllables.md).
Die drei Entwicklungsstarts sind 16530–16532. Die erste Hälfte A
ist dieselbe wie bei [der späten Übung](dialog-words-suffix.md).
Für B hat jeder Name genau einen Partner mit vertauschten Endsilben.
Jedes ungeordnete Paar wird in allen vier Kombinationen geübt.
Für das Beispiel Wolf stehen die Zellen für die gewünschte freie Ausgabe.

| Definition | Frage zu Kofemi | Frage zu Komife |
|---|---|---|
| Kofemi | `4.` | `?.` |
| Komife | `?.` | `4.` |

Beim Raben wird die passende Antwort `2.`. Die Bezeichnungen dienen
nur der Illustration. 36 Paare mal acht Aufgaben, 159 Durchgänge,
jeweils drei Paare pro Batch ergeben 1.908 Updates mit B.
B enthält gleich viele passende und unpassende Definitionen. Die
frühere Übung enthielt weniger negative Fälle und einige Fragen
ohne Definition. Ein direkter Unterschied zu früher kann deshalb
auch an der Häufigkeit der Antworten liegen.

## Wie viele Unterscheidungen bleiben gemeinsam erhalten?

„Tausch“ und „Alle fünf“ zählen wie bei der [Paarbewertung](dialog-words-assignments.md)
volle Antworten bei unveränderter Frage zu zwei bzw. fünf Definitionen.
Für einen ganzen Namen müssen alle 97 Antworten stimmen. Jede der
144 Fragen ohne Definition wird in jedem Plan mit `?.` beantwortet.

| Plan | Passend /288 | Tausch /288 | Alle fünf /288 | Ganze Namen /144 |
|---|---:|---:|---:|---:|
| late | 204 | 151 | 47 | 12 |
| shuffle | 280 | 0 | 0 | 0 |
| mixed | 288 | 0 | 0 | 0 |
| early | 283 | 0 | 0 | 0 |
| spaced | 170 | 41 | 11 | 0 |
| stagger | 285 | 149 | 126 | 50 |
| gaps | 178 | 29 | 14 | 12 |
| plastic | 253 | 161 | 4 | 0 |
| static | 189 | 138 | 3 | 3 |

Die ersten sechs Zeilen unterscheiden sich nur in der Reihenfolge
derselben Batches. `late` übt erst A, dann B. `shuffle` mischt alle
Batches, `mixed` wechselt ab dem ersten Update, `early` beginnt mit B.
`spaced` übt 636 A, dann 106-mal zwölf B und zwölf A, am Ende 636 B.
`stagger` beginnt mit 1.272 A, dann 1.272 B und wiederholt danach
636-mal A und B im Wechsel. Dieser Plan steigert die gleichzeitige
Beherrschung, beim isolierten Tausch bleibt er um zwei Paare unter `late`.

Die letzten drei Zeilen verwenden die Reihenfolge von `late`.
`gaps` verteilt zusätzliche Pausen ab der zweiten Hälfte, `plastic`
aktiviert Oja und Strukturentwicklung, `static` deaktiviert das
Schreiben kurzer Spuren. Unabhängig vom Plan übersteht bei der
[Zeitprüfung](dialog-words-rhythm.md) kein Tauschpaar alle sieben
Zeitlagen, auch bei Wertung nur des ersten Zeichens.

## Kosten

27 Graphen, anfangs 166 Neuronen und 3.801 Synapsen, 3.816 Updates
zu 24 Aufgaben, 2.539.548 Übergänge und 183.168 Zielzeichen je Graph.
Der Plan `gaps` benötigt zusätzlich 30.528 leere Takte. Training
5.472,32 CPU-s, freie Antworten 516,21 CPU-s, Einfrieren 0,71 CPU-s,
Zeitprüfung 35,12 CPU-s, höchster RSS 161.164 KiB pro Prozess.

~~~sh
cd docs/benchmarks
d=dialog-words/squares
python3 -B tools/dialog_word_squares.py "$d.json.gz" --prior dialog-words/suffix.json.gz
python3 -B tools/dialog_word_acquisition.py "$d.json.gz"
python3 -B tools/dialog_word_rhythm.py "$d.json.gz" "$d-rhythm.json.gz"
~~~

[Programm](tools/dialog_word_squares.py) · [Trainingsverlauf und Antworten](dialog-words/squares.json.gz) · [Zeitprüfung](dialog-words/squares-rhythm.json.gz)
