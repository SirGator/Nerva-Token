# Welche Zustände tragen die Antwort auf eine späte Frage?

Bei den [20 Prüfgraphen](dialog-words-binding.md) mit früher
Konfliktübung ist die erste Entscheidung nach dem Löschen der
synaptischen Spuren unmittelbar vor der Frage **1.920-mal
unverändert**. Ein Zurücksetzen der Zellaktivität einschließlich
lokaler Freisetzungsvorgeschichte lässt dagegen **keine einzige
vollständige Achtergruppe** übrig. Dieses Ergebnis gilt für den
kurzen Abstand innerhalb dieser Aufgabe. Eine Spur kann den
Zellzustand bereits vor dem Eingriff beeinflusst haben.

## Messung am eingefrorenen Graphen

Bei `A1B2?A` beobachten wir nach dem letzten A und einem weiteren
freien Netzwerktakt alle elf Ausgänge. Die vier Konfliktfragen
`A1B2?A`, `A1B2?B`, `A2B1?A` und `A2B1?B` ergeben die Abstände
\(a,b,c,d\) zwischen den Logits der Zellen 1 und 2. Die
[mathematische Herleitung](https://github.com/SirGator/NERVA_Math/blob/main/docs/context-binding.md)
gilt für beliebige Antwortmechanismen.

* Die gemischte Differenz \(D=(a-b)-(c-d)\) ist null, wenn sich
  die Beiträge der Vorgeschichte und der Frage einfach addieren.
* Der kleinste Abstand in die richtige Richtung ist
  \(m=\min(a,-b,-c,d)\). Ein positives \(D\) ist bei vier
  richtigen Konfliktentscheidungen notwendig. Erst ein positives
  \(m\) trennt die beiden Kandidaten strikt in allen vier Fällen.
  Ein drittes Zeichen könnte immer noch gewinnen.

Die folgende Tabelle zählt die richtigen **ersten** Entscheidungen.
Bei allen 30.720 ungestörten Fragen reproduziert die Messung die
erste freie Ausgabe. Die [vollständige Antwort](dialog-words-binding.md)
enthält zusätzlich einen Punkt. Abstände sind Logitdifferenzen,
keine Wahrscheinlichkeiten. Jede Spalte mit Median bezieht sich
auf die 240 gerichteten Namenspaare des jeweiligen Lernstands.

| Lernfolge | Update | Konflikte / 960 | Alle vier richtig / 240 | Gleiche Werte / 960 | D positiv / 240 | Median D | Median m |
|---|---:|---:|---:|---:|---:|---:|---:|
| Früh |540|589|20|50|226|0,104|−0,104|
| Früh |1080|899|193|0|239|5,231|0,759|
| Früh |1620|799|143|959|217|3,590|0,197|
| Früh |2160|882|180|957|238|5,241|0,462|
| Gemischt |2160|483|4|960|61|−0,004|−0,055|
| Spät |2160|471|0|960|44|−0,003|−0,048|
| Gleichverteilt |2160|484|2|960|47|−0,005|−0,059|

Bei den beiden Graphen, die von zwölf gelösten Konfliktgruppen
auf null zurückfallen, sinkt der Median von D bei Start 16571
von 3,651 auf 0,470, bei 16582 von 5,368 auf 0,107. Beide treffen
am Ende alle 48 Fälle mit gleichen Werten. Start 16583 fällt
ebenfalls zurück, von 7,969 auf 0,266, erholt sich aber bis zum
Ende auf 3,387 mit zehn vollständigen Gruppen. Die Messung
lokalisiert den Rückgang in den Antworten. Sie isoliert noch
keine einzelne geänderte Synapse.

## Eingriffe am letzten Lernstand

Die nächste Tabelle betrifft allein die früh mit Konflikten geübten
Graphen bei Update 2.160. Jeder Eingriff wirkt ein einziges Mal
direkt nach dem angegebenen Präfix. Danach läuft die übliche
neuronale und synaptische Dynamik einschließlich neuer
Schreibvorgänge weiter. Die Fragen und die insgesamt 13 Takte
vor der ersten Ausgabe bleiben gleich.

| Zurückgesetzt | Nach | Geänderte Wahlen / 1920 | Erste Entscheidung richtig / 1920 | Alle acht / 240 | Alle vier Konflikte / 240 |
|---|---|---:|---:|---:|---:|
| Nichts | `A1B2?` |0|1839|180|180|
| Spuren | `A1` |0|1839|180|180|
| Spuren | `A1B2` |1|1838|179|179|
| Spuren | `A1B2?` |0|1839|180|180|
| Zellen | `A1` |520|1367|0|0|
| Zellen | `A1B2` |1663|264|0|0|
| Zellen | `A1B2?` |931|960|0|0|
| Beides | `A1B2?` |931|960|0|0|

Die Spurenintervention entfernt temporäre synaptische Zustände bei
erhaltener Aktivität. Die Zellintervention entfernt auch ausstehende
Impulse und lokale Freisetzungsvorgeschichte. Nach `A1B2?` ergibt
sie exakt dieselben 1.920 Entscheidungen wie das gemeinsame Löschen.
Die verbliebenen Spuren ändern einzelne Logits. Die Diagnose erlaubt
keine Aussage über die Notwendigkeit dieser Spuren im Training.

## Reproduktion

[Archiv der 57.600 Beobachtungen](dialog-words/cuts.json.gz).
Gespeichert werden die tatsächlich gewählte Zelle und die beiden
Logits für 1 und 2. Jeder Zwischenstand wird gegen den ursprünglichen
Modellhash geprüft. 320 CPU-Prozesse auf dem Ryzen 9 7900X, bis zu
drei parallel, zusammen 4,85 CPU-Sekunden, höchster RSS 39.984 KiB.

~~~sh
tools=docs/benchmarks/tools
d=docs/benchmarks/dialog-words
python3 -B "$tools/dialog_word_interactions.py" "$d/confirmation.json.gz" "$d/cuts.json.gz"
~~~

Für eine eigene Messung zuerst die [80 Trainingsläufe](dialog-words-binding.md)
mit den dort angegebenen Befehlen erzeugen. Danach die beiden
eigenen Pfade zu Archiv und Modellordner einsetzen.

~~~sh
python3 -B "$tools/dialog_word_interactions.py" "$root/test.gz" "$root/cuts.gz" --root "$root/run" --binary "$bin"
~~~

Das [erneute Training ohne einzelne Mechanismen](dialog-words-mechanisms.md)
prüft ihre Wirkung während des Lernens.
