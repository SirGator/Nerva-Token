# Die Zellinitialisierung überträgt den Erfolg der kurzen Bindungsaufgabe nicht

Keiner der vier Sprachgraphen löst beide Anordnungen eines
unbekannten Python-Namens in derselben Aufgabe. Im [Prüfplan](dialog-lexicon-cells-protocol.md)
verlangten wir bei Änderung beider Parameter mindestens 26 zusätzliche
Paare von 256. Die zweite Bedingung, mindestens 160 von 256 neuen
Kombinationen vertrauter Begriffe, ist mit 161 knapp erfüllt.

## Freie Antworten

Jede Zeile verwendet dieselben 8.064 deutschen Fragen der
[Referenz](dialog-lexicon-speed.md) über 18 Epochen mit Start 16464.
Die Trainingsdaten enthalten beide Leserichtungen anderer Namen.
514 Eingangsports und 514 Ausgangsports sind in allen Varianten
identisch. Die Namen der Aufgabe, der Operator und die Zahl müssen
gemeinsam stimmen. Der Prüfer zerlegt Ausdrücke syntaktisch und
führt keinen erzeugten Code aus.

| Geänderte Startwerte | Ausdruck / 512 | Richtige Operation | Richtige Zahl | Verdopplung | Exakt gleicher Text und Abbruch / 256 | Vertraute Begriffe neu kombiniert / 256 |
|---|---:|---:|---:|---:|---:|---:|
| [Keine](dialog-lexicon/t2-pair-16464.json.gz) |35|482|475|370|191|213|
| [Gedächtnisfaktor](dialog-lexicon/cells-memory-16464.json.gz) |6|321|270|107|207|122|
| [Zellupdate](dialog-lexicon/cells-gate-16464.json.gz) |13|444|435|324|198|175|
| [Beide](dialog-lexicon/cells-both-16464.json.gz) |22|377|373|293|205|161|

Die 224 Paare, bei denen beide Namen sicher aus zwei einzelnen
Zeichenports bestehen, ergeben in derselben Reihenfolge 34, 5, 13
und 19 richtige Einzelantworten von 448. Auch die Zahl der **beidseitig
richtigen Namen allein** bleibt jeweils null. Beim niedrigeren
Gedächtnisfaktor allein sinkt die Zahl der Verdopplungen deutlich.
Gleichzeitig erscheinen 100-mal einzelne passende Buchstaben und
die Zahl syntaktisch lesbarer Ausgaben fällt von 485 auf 352.

## Aufwand

Pro Lauf 4.536 Updates, 5.805.756 Übergänge, 963.486 Zielentscheidungen,
1.220 Neuronen und 47.620 Verbindungen am Ende. Die NLL ist der im
letzten Trainingsabschnitt protokollierte Verlust. Die beiden
Änderungen mit geringerem Verlust verbessern die Leistung bei neuen
Namen nicht. Die Messung betrifft einen Start und diese Übungsfolge.

| Geänderte Startwerte | NLL | Training s | Max. RSS KiB | GPU-Stichprobe MiB |
|---|---:|---:|---:|---:|
| Keine |0,2151|349,95|370128|490|
| Gedächtnisfaktor |0,3220|367,01|373048|522|
| Zellupdate |0,1495|355,56|372040|490|
| Beide |0,1542|358,18|371256|522|

Die GPU-Angabe ist die höchste Prozessstichprobe im Abstand von
500 ms auf der RTX 3060. Verläufe und Kosten der getrennten Auswertung
sind in den Archiven enthalten. Die Referenz wird wiederverwendet.

~~~sh
tools=docs/benchmarks/tools
d=docs/benchmarks/dialog-lexicon
for x in t2-pair cells-both cells-memory cells-gate
do
  python3 -B "$tools/dialog_lexicon.py" "$d/$x-16464.json.gz"
done
cargo build --release --locked --example neural_dialog --features checkpoint,cuda
root=$(mktemp -d)
for x in base both memory gate
do
  python3 -B "$tools/dialog_lexicon.py" "$root/$x.gz" --train "$root/$x" \
    --variant pair --ticks 2 --cells "$x" --seed 16464 --device 0
done
~~~
