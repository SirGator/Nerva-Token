# Kappung, lokale Schreibhemmung und spätere Antworten

Die [erste Messung mit Vorspann](dialog-history.md) ergab nach
256 Tokens bei Wiederholung und Fließtext je 0 von 160 richtigen
Antworten mit der Zellregel. Im selben eingefrorenen Netz beeinflusst
die [vorhandene Schreibregel](../neural-dialog.md) die beiden
Fälle sehr unterschiedlich. Wir ändern sie hier während der gesamten
Inferenz, auch während der eigentlichen Frage. Es gibt keine
Information darüber, welche Wörter wichtig sind.

| Schreiben | Ohne Vorspann | Wiederholung 256 | Wiederholung 1.024 | Fließtext 256 | Fließtext 1.024 |
|---|---:|---:|---:|---:|---:|
| [Wie trainiert](dialog-history/mixed.json.gz) |131|0|0|0|0|
| [Zehntel der Stärke](dialog-history/mixed-lower.json.gz) |131|85|0|4|0|
| [Lokale Hemmung](dialog-history/mixed-sensitive.json.gz) |131|101|101|5|4|
| [Kein Schreiben](dialog-history/mixed-dry.json.gz) |131|103|103|9|9|

**Die lokale Hemmung verhindert die Kappung, löst die Aufgabe nach
Fließtext aber nur viermal.** Auch ganz ohne Spuren kommt das Netz
hier nur auf neun Treffer. Das spricht dafür, die Verarbeitung
unterschiedlicher Vorgeschichten im Training zu untersuchen. Für diese
Aufgaben ist der Vorspann grundsätzlich irrelevant. Eine Regel, die
alles verwirft, wäre hier im Vorteil. Die Messung belegt keinen
Gewinn bei Aufgaben mit relevanter Vorgeschichte.

## Was die Regel ändert

Bei einer lokalen Freigabe seien \(e\) die vorzeichenbehaftete
Koaktivität und \(z=s/(0{,}001+|s|)\) die normalisierte Spur.
Die Änderung vor der Begrenzung ist

\[
 \Delta s = \alpha \cdot 0{,}225 e
 \cdot \sigma(-0{,}5+12|e|+m|z|+d e z).
\]

Die trainierte Einstellung nutzt \(\alpha=0{,}65, m=9, d=8\).
Wir verringern entweder \(\alpha\) auf 0,065 oder ändern bei
ursprünglicher Stärke \(m,d\) auf −6 und −12. Letzteres reduziert
gleichgerichtete Änderungen bei bereits belegter Spur und öffnet
die Schreibregel stärker für Gegenzeichen. Die bisherige Freigabe
und die neuronalen Eigenschaften bleiben gleich. Für die
[formale Schranke in Lean](https://github.com/SirGator/NERVA_Math/blob/main/docs/write-limit.md)
reichen die Begrenzung der Koaktivität und die lokale Freigabezahl.
Bei Start aus Ruhe und bis zu 3.072 Takten bleibt jede Spur bei
dieser Einstellung in reeller Arithmetik im Betrag unter 0,773.

## Zustand vor der Frage

Nach 1.024 Tokens je Vorspann. Die Messung der Spuren bezieht sich
auf die 44.087 aktiven Kanten mit von null verschiedener Grundamplitude.
Die Spalte „Mittlerer Betrag“ gewichtet nach dem Betrag der
Grundamplitude. Die letzte Spalte zählt Zellen mit mindestens 0,95
absoluter Aktivität unter den 1.732 Neuronen.

| Text | Einstellung | Spuren ungleich null | Bei ±0,9 | Mittlerer Betrag | Stark aktive Zellen |
|---|---|---:|---:|---:|---:|
| Wiederholung | Wie trainiert |16.405|13.745|0,4755|585|
| Wiederholung | Zehntel |16.187|806|0,1228|59|
| Wiederholung | Lokale Hemmung |15.325|0|0,0055|0|
| Wiederholung | Kein Schreiben |0|0|0|0|
| Fließtext | Wie trainiert |19.277|14.106|0,5040|554|
| Fließtext | Zehntel |19.277|866|0,1466|101|
| Fließtext | Lokale Hemmung |19.277|0|0,0132|2|
| Fließtext | Kein Schreiben |0|0|0|1|

Die [Zustandsdaten](dialog-history/activity-mixed.json) enthalten
zusätzlich die Zahl aller Änderungen mit und ohne Kappung auf
allen Kanten über die gesamte Zeit. Bei der lokalen Hemmung trat
keine einzige Kappung auf. Beim [Netz ohne Zellregel](dialog-history/activity-base.json)
liegen nach 1.024 Tokens Fließtext 16.193 Spuren an einem Grenzwert.
Die Daten beschreiben zwei Netze der Initialisierung 16452. Die
Einstellungen sind explorative Eingriffe nach der ersten Messung.
Sie wurden hier noch nicht von Anfang an mittrainiert.

## Reproduktion

~~~sh
tools=docs/benchmarks/tools
cargo build --release --locked --features cuda,checkpoint --example neural_dialog
python3 -B "$tools/dialog_activity.py" /tmp/states.json --model "$MIXED"
python3 -B "$tools/dialog_activity.py" /tmp/base.json --model "$BASE" --trained
python3 -B "$tools/dialog_history.py" /tmp/history.json.gz --model "$MIXED" --writes 0.65 -0.5 12 -6 -12
python3 -B "$tools/dialog_activity.py" docs/benchmarks/dialog-history/activity-mixed.json
python3 -B -m unittest discover -s "$tools" -p 'test_dialog*.py'
~~~

Die Modelle sind im [Leseprotokoll](german-reading-protocol.md)
fixiert. Die drei zusätzlichen Antwortläufe dauerten je 73,26 bis
75,95 s mit maximal 67.456 KiB RSS. Die fünf Zustandsläufe benötigten
je 3,88 bis 4,12 s mit maximal 67.312 KiB RSS. CPU, teils parallele
Last, keine Aussage über Geschwindigkeit im Einzelbetrieb.
