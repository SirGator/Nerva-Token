# Welche Plastizität hilft bei der Zuordnung zu einem Namen?

**Die vollständige Entwicklung verfehlt das primäre Kriterium.**
Gegenüber dem festen Graphen gewinnt sie 18 von 240 möglichen
Achtergruppen und verbessert 9 von 20 Starts. Vier bleiben gleich,
sieben verschlechtern sich. Der [vorab festgelegte Vergleich](dialog-words-plasticity-protocol.md)
verlangte mindestens 24 zusätzliche Gruppen und 12 bessere Starts.
Die separate Zuverlässigkeitsgrenze von 16 Starts erreicht sie genau.

## Aufgabe und Messung

Jedes Symbol hat einen eigenen Eingangsport und einen eigenen
Ausgangsport. Für `A1B2?A` ist `1.` richtig. Beide Eigenschaften
wechseln unabhängig voneinander und wir fragen beide Namen ab. Alle
acht Antworten einschließlich des Punkts müssen stimmen. Die beiden
Richtungen eines Namenspaares liegen im selben Teil des Datensatzes.
Die 20 Starts 16588 bis 16607 liefern je 18 geübte und zwölf neue
Gruppen. Jedes Profil beginnt mit demselben Graphen seines Starts.
Die [Übungsreihenfolge](dialog-words-binding.md) und die gemeinsamen
Gradienten bleiben gleich.

**O** bezeichnet die zusätzliche Gewichtsänderung nach Oja, **G**
32 neue Relaiszellen, **F** aktivitätsabhängige Synapsenbildung und
**P** Pruning. Die [Auswahl](../neural-dialog.md) betrifft die
langfristige Entwicklung. Während der Ausgabe bleiben die kurzfristigen
synaptischen Spuren aktiv. Ein Start zählt als zuverlässig, wenn
mindestens 17 der 18 geübten und 8 der 12 neuen Gruppen vollständig
gelingen.

| Auswahl | Geübt / 360 | Neue Antworten / 1920 | Neu vollständig / 240 | Zuverlässig / 20 | Kanten am Ende |
|---|---:|---:|---:|---:|---:|
| Fest |306|1802|169|14|945|
| O |272|1781|153|12|945|
| G |223|1703|113|10|1009|
| OG |230|1701|121|11|1009|
| F |270|1769|147|13|1033|
| OF |330|1855|194|17|1032–1033|
| GF |311|1818|175|15|1400–1418|
| OGF |310|1827|181|16|1404–1420|
| P |270|1756|143|12|849–850|
| OP |279|1759|139|12|849–850|
| GP |181|1643|81|6|913–914|
| OGP |219|1691|112|9|913–914|
| FP |296|1813|172|15|936–938|
| OFP |321|1838|188|16|937–938|
| GFP |304|1802|165|13|1302–1322|
| OGFP |314|1840|187|16|1301–1321|

## Wie hängt der Effekt von anderen Verfahren ab?

Für jedes Verfahren vergleichen wir die acht Paare mit identischer
Auswahl der drei übrigen Verfahren. Die Einheit ist die Zahl
zusätzlicher vollständiger neuer Gruppen pro Start. Für zwei Verfahren
mitteln wir über die vier Einstellungen der übrigen Verfahren.
Beispielsweise wird für OF jeweils `(OF − O) − (F − fest)` gerechnet.

| Effekt | Mittelwert | Positiv | Gleich | Negativ |
|---|---:|---:|---:|---:|
| O | +0,6875 |12|1|7|
| G | −1,0625 |6|0|14|
| F | +2,3625 |16|0|4|
| P | −0,4125 |5|0|15|
| OG | +0,30 |11|0|9|
| OF | +0,90 |10|0|10|
| OP | +0,25 |9|2|9|
| GF | +2,30 |16|0|4|
| GP | −0,30 |8|0|12|
| FP | +1,20 |14|1|5|

Zusätzliche Synapsen helfen im Mittel, während F allein 22 Gruppen
gegenüber dem festen Graphen verliert. Besonders stark ist der
Unterschied bei Relaiswachstum. Dort stehen zusätzliche Zellen und
wesentlich mehr freie Kontakte zur Verfügung. Ein rein funktionaler
Vorteil der Platzierung ist damit ungeklärt. OF erreicht in dieser
Stichprobe die meisten vollständigen Gruppen. Der [Folgeversuch](dialog-words-formation-protocol.md)
prüft diese nachträgliche Auswahl mit neuen Starts.

## Aufwand und Nachprüfung

320 Trainingsläufe zu je 2.160 Updates, 51.840 Folgen, 103.680
Zielzeichen, 362.880 Übergängen und 777.600 Takten. Die Prozesse
auf dem Ryzen 9 7900X verbrauchten zusammen 4.477,60 CPU-s im Training,
46,39 CPU-s bei der Ausgabe und 2,68 CPU-s für den Export. Höchster RSS
51.320 KiB je Prozess. Bis zu sechs Trainingsprozesse liefen parallel.
Das [Archiv](dialog-words/factorial.json.gz) umfasst die Verläufe der
Struktur, die Antworten an vier Zeitpunkten und den Ressourcenverbrauch.

~~~sh
tools=docs/benchmarks/tools
python3 -B "$tools/dialog_word_plasticity.py" docs/benchmarks/dialog-words/factorial.json.gz
python3 -B -m unittest discover -s "$tools" -p test_dialog_word_plasticity.py
cargo build --release --locked --example neural_dialog --features checkpoint
root=$(mktemp -d)
python3 -B "$tools/dialog_word_plasticity.py" "$root/data.gz" \
  --binary target/release/examples/neural_dialog --train "$root/run" --jobs 6
~~~
