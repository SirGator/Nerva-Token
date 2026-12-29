# Welche Stellen muss ein Netz gleichzeitig üben?

In der [späten Übung](dialog-words-suffix.md) gelang es manchen Netzen,
die Vertauschung der Endsilben zu erkennen. Dabei verloren sie oft
die Fähigkeit, eine einzelne geänderte Silbe zu erkennen. Der neue
Versuch zeigt eine Abwägung zwischen den beiden Zielen.

Alle Varianten reproduzieren die ersten zwei Epochen von `finish`
mit identischen Modellsummen und Antworten. Danach variiert, womit
jeder der 72 Namen verglichen wird. Bei T werden die letzten beiden
Silben vertauscht. Sonst ändert sich nur die erste, mittlere oder
letzte Silbe. Die vier Zahlen je Zeile zählen die 106 Partnerwahlen
pro Name vor Ersetzung eines Teils der negativen Fragen durch
Fragen ohne Definition. Eine Rotation der Partner innerhalb jeder
Gruppe gleicht die Gesamthäufigkeiten aus. Die Daten stammen aus
denselben drei Entwicklungsstarts 16530–16532.

| Variante | T / erste / Mitte / letzte | Passend | Paar mit T | Paar mit erster | Paar mit Mitte | Paar mit letzter | Alle fünf | Ganze Namen /144 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Vor der Änderung, Epoche 2 | | 287 | 1 | 287 | 185 | 179 | 1 | 0 |
| Referenz `finish` | 106 / 0 / 0 / 0 | 280 | 145 | 280 | 184 | 98 | 59 | 24 |
| `sparse` | 100 / 2 / 2 / 2 | 288 | 144 | 278 | 192 | 76 | 31 | 22 |
| `mostly` | 82 / 8 / 8 / 8 | 288 | 110 | 288 | 192 | 148 | 80 | 10 |
| `first` | 53 / 53 / 0 / 0 | 284 | 0 | 284 | 159 | 171 | 0 | 0 |
| `middle` | 53 / 0 / 53 / 0 | 288 | 85 | 288 | 194 | 117 | 20 | 4 |
| `last` | 53 / 0 / 0 / 53 | 285 | 3 | 285 | 189 | 187 | 3 | 0 |
| `both` | 53 / 0 / 26 / 27 | 288 | 1 | 288 | 192 | 190 | 1 | 0 |
| `all` | 53 / 17 / 18 / 18 | 288 | 0 | 288 | 192 | 190 | 0 | 0 |
| `rare` | 28 / 26 / 26 / 26 | 287 | 2 | 287 | 190 | 189 | 2 | 0 |

Jede Leistungsspalte außer der letzten hat 288 Versuche. Bei einem
Paar muss zur selben Frage sowohl die passende als auch eine
abgeänderte Definition richtig beantwortet werden. Alle fünf verlangt
gleichzeitigen Erfolg bei der passenden Definition und allen vier
Änderungen. »Ganze Namen« verlangt beide Tierarten, alle anderen
Fragen bei festgehaltener Definition und die Frage ohne Definition.

**Die Wahl des Maßstabs ändert die Rangfolge.** `mostly` gewinnt
gegenüber `finish` 21 Fälle bei allen fünf Aufgaben, verliert aber
14 vollständige Namen. Von den vor der zweiten Hälfte beherrschten
Paaren mit einzeln geänderter Endsilbe verliert `mostly` 36 und
erwirbt 5 neue. Bei `finish` sind es 91 verlorene und 10 neue. Der
Erfolg von `middle` mit 85 erkannten Vertauschungen entfällt komplett
auf 16530. Im dritten Start löst keine Variante alle fünf Aufgaben
auch nur für einen Fall. Ein optimales Verhältnis ist damit offen.

## Prüfung und Kosten

[Messdaten](dialog-words/positions.json.gz) ·
[Referenz](dialog-words/suffix.json.gz)

~~~sh
p=docs/benchmarks/tools
root=docs/benchmarks/dialog-words
python3 -B "$p/dialog_word_positions.py" "$root/positions.json.gz" --prior "$root/suffix.json.gz"
for s in positions suffix
do
  python3 -B "$p/dialog_word_acquisition.py" "$root/$s.json.gz" --details
done
~~~

Für eigenes Training das erste Programm mit freiem Archivnamen,
`--train NEUER_ORDNER --binary target/release/examples/neural_dialog --jobs 5`
starten. 24 Graphen mit 67 + 32 + 67 Zellen, 3.801 Synapsen,
3.816 Updates zu 24 Beispielen, 183.168 Zielentscheidungen und
2.697.912 Takten pro Netz. Gesamtaufwand für Training, Antworten
und Einfrieren 5.054,16 + 477,10 + 0,65 CPU-s. Höchster RSS je
Prozess 282.204 KiB.
