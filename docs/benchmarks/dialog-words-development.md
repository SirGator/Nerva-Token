# Welche Erfahrungen tragen die Reihenfolge eines Namens?

Wir untersuchen die frühen Fähigkeiten aus dem
[gemeinsamen Versuch](dialog-words.md) getrennt. Das sind
**Entwicklungsdaten**. Die Auswahl der Reizdauer wurde anschließend
in einem [eigenen Vergleich](dialog-words-speed.md) geprüft.

## 1. Das Ende einer Antwort mitlernen

Je sechs Graphen 16530 bis 16535, je 1.530 Updates zu 24 Folgen.
In den ersten vier Zeilen immer dieselben 7.344 Einzelzeichen und
29.376 Namen. Einzeltreffer enthalten den abschließenden Punkt.
Die letzte Spalte verlangt beide Richtungen desselben Paars.

| Abfolge | Ein Zeichen / 36 | Geübt / 108 | Neu / 72 | Beide / 36 |
|---|---:|---:|---:|---:|
| Erst Einzelzeichen, dann Namen |0|108|30|7|
| Die Batches gemischt |36|108|34|8|
| Einzelzeichen innerhalb der Batches |36|108|34|9|
| 153 erste Updates nur Einzelzeichen, dann gemischt |36|108|30|3|
| Ausschließlich Namen |0|108|31|6|
| Innerhalb, Abschluss weggelassen |36|108|33|6|
| Innerhalb, Fragezeichen weggelassen |36|108|35|8|
| Innerhalb, 32 statt 16 Kernzellen und 24 statt 12 Kontakte |36|108|34|10|

Bei der ersten Zeile stimmen weiterhin alle 36 Anfangsbuchstaben.
Innerhalb der Batches treffen die Graphen bei 66/72 neuen Namen den
Anfang, bei 37 den zweiten Buchstaben und 34-mal beide. Ein falsch
gewählter erster Buchstabe verändert den Folgereiz. In der Zeile
ohne Abschluss wird nur die Schreibweise bewertet. Die letzten vier
Zeilen ändern Trainingsmaterial, Dauer oder Graphgröße.

## 2. Mehr Partner pro Buchstabe bei gleicher Häufigkeit

Je sechs Graphen 16542 bis 16547. Zwei Gruppen aus je sechs
Buchstaben. Die Testmenge bleibt in jeder Bedingung gleich. Pro
Graph 38.880 Folgen, 1.620 Updates und 181.440 Übergänge. Jeder
Buchstabe erscheint 540-mal allein und je 2.700-mal an erster
und zweiter Stelle. Die ersten sechs Zeichen bilden eine Gruppe,
die übrigen sechs die andere. `3 + 6` meint die drei geübten
Nachbarn der eigenen und alle sechs der anderen Gruppe. Die
Verdopplungen erweitern die Übungsmenge um einen weiteren Partner.
Gleiche Zeichen werden im gemeinsamen Test nie verlangt.

| Geübte Partner | Geübte Namen | Neue / 144 | Beide / 72 |
|---|---:|---:|---:|
| 3 eigene |216/216|48|5|
| 3 andere |216/216|32|5|
| 1 eigener und 2 andere |216/216|49|11|
| 3 + 3 |432/432|73|17|
| 3 + 6 |629/648|83|23|
| 3 eigene und Verdopplungen |288/288|55|11|
| 3 + 6 und Verdopplungen |692/720|83|26|
| 3 + 6 mit 32 Kernzellen und 24 Kontakten |647/648|100|35|

Alle 72 Einzelzeichen stimmen in jeder Schlussmessung. Mehr
unterschiedliche Partner reduzieren gleichzeitig die Wiederholung
jedes einzelnen Namens. Die Aufteilung auf Gruppen verändert auch
die Struktur der Erfahrungen.

## 3. Zeit und Anordnung

Vier der sechs Entwicklungsgraphen, 16542 bis 16545, jeweils
mit neun Partnern. **Exakt dieselben Zeichenfolgen**, entweder in
geänderter Reihenfolge oder mit geänderten Einstellungen. Die
Referenz gruppiert beide Richtungen, verwendet vier Takte,
16 Kernzellen und zwölf Eingangsbindungen pro Rezeptor. Bei
`Ausgewogen` kommt in jeder Gruppe von zwölf Namen jeder Buchstabe
an jeder Position genau einmal vor. Dazu wird ausschließlich der
Trainingssatz in vollständige Paarungen aufgeteilt. Die Inferenz
besteht in allen Bedingungen aus freien neuronalen Schritten.

| Einzelne Änderung | Geübt / 432 | Neu / 96 | Beide / 48 |
|---|---:|---:|---:|
| Referenz |418|57|16|
| Gleicher Anfang zusammen |318|46|9|
| Gleiches Ende zusammen |292|48|10|
| Ausgewogen |428|69|24|
| Nur Anfänge ausgewogen |424|64|19|
| Einzelne Namen gemischt |413|58|19|
| Zwei Takte |432|93|45|
| Drei Takte |432|80|34|
| Fünf Takte |420|55|14|
| Kernkoeffizient anfangs 0 |410|60|18|
| Kernkoeffizient anfangs 0,8 |432|58|16|
| Zell-Gate anfangs −1, 4, −0,5 |432|75|31|
| Zell-Gate anfangs −4, 0, −0,5 |432|79|35|
| Zell-Gate anfangs 0, 8, −0,5 |431|37|11|
| Zell-Gate anfangs 4, 8, −0,5 |432|39|10|
| Lernrate 0,002 |165|40|2|
| Lernrate 0,01 |432|70|26|
| 16 Kontakte |428|65|20|
| Strukturelle Entwicklung mit lokaler Oja-Regel |403|68|23|
| 24 Kernzellen und 24 Kontakte |432|64|21|

In jeder Schlussmessung 48/48 Einzelzeichen richtig. Das Gate
bleibt lernbar. Ein anfänglicher Koeffizient null deaktiviert den
jeweiligen Beitrag nur beim Start. Änderungen der Kontaktzahl
verändern auch die interne Vernetzung und Startgewichte.

## Ressourcen

Ryzen 9 7900X, bis zu fünf gleichzeitig laufende Prozesse. Summierte
CPU-Zeit, je Spalte maximaler Prozess-RSS in KiB. Je Graph fünf
Zwischenstände. Die Originaldaten enthalten Rezepte, Lernkurven,
Hashes und freie Antworten einschließlich der falschen Ausgaben.

| Archiv | Graphen | Training s / KiB | Export s / KiB | Auswertung s / KiB |
|---|---:|---:|---:|---:|
| [Abfolge](dialog-words/copy.json.gz) |48|230,28 / 65252|0,29 / 65252|0,94 / 65252|
| [Vielfalt](dialog-words/diversity.json.gz) |48|341,11 / 36076|0,35 / 36076|3,16 / 36076|
| [Anordnung und Zeit](dialog-words/order.json.gz) |80|536,72 / 38036|0,59 / 38036|6,30 / 38036|

~~~sh
for x in copy diversity order
do
  python3 -B "docs/benchmarks/tools/dialog_word_$x.py" "docs/benchmarks/dialog-words/$x.json.gz"
done
~~~

Jedes Programm trainiert mit neuem Archivpfad und den zusätzlichen
Parametern `--train NEUES_VERZEICHNIS --binary target/release/examples/neural_dialog`
die entsprechenden Modelle. Die vollständigen CPU-Prüfungen verwenden
denselben Build von `neural_dialog` mit `--features checkpoint`.
