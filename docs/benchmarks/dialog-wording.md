# Welche Hinweise helfen bei neuen Programmierfragen?

**239 statt 101 richtige Ausdrücke** auf 256 Fragen mit verändertem
Wortlaut. Auf weiteren 256 neuen Fragen sinkt die Zahl von 83 auf 62.
Auch die bekannten Anweisungen leiden. Die im [Versuchsplan](dialog-wording-protocol.md)
geforderte Untergrenze von jeweils 230 bei neuen Kombinationen
und anderer Satzreihenfolge ist beim variablen Plan verfehlt.
Der Vorteil bei einer Formulierung überträgt sich nur eingeschränkt.

## Der kontrollierte Vergleich

`linked` koppelt eine Art, die Aufgabe zu formulieren, an einen
festen Ausgabehinweis und eine feste Reihenfolge. `crossed`
variiert die Zuordnung und Reihenfolge bei gleichem Wortbestand.
Beide Trainingsdateien enthalten 8.064 Dialoge und dieselben
Zielausdrücke. Beide Graphen starten mit 16463 und trainieren
24 Epochen. Die [alten Modelle](dialog-programs.md) erhalten die
zusätzlichen Fragen nachträglich. Sie hatten andere Trainingsbedingungen.

| Lauf | Kombination | Reihenfolge | Wortlaut | Neue Namen | Zwei Stellen | Summe von 1.280 | Weitere 256 | Gemeinsame 160 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Wechselnde Reihenfolge](dialog-wording/varied.json.gz) |256|256|0|0|0|512|0|64|
| [Auch zweistellig](dialog-wording/width.json.gz) |233|236|0|0|26|495|6|64|
| [Gekoppelt](dialog-wording/linked-16463.json.gz) |232|237|101|0|47|617|83|75|
| [Variabel](dialog-wording/crossed-16463.json.gz) |166|217|239|0|25|647|62|80|

Die ersten fünf Gruppen enthalten je 256 Fragen. Die 160 gemeinsamen
sind eine Teilmenge dieser fünf Gruppen. Im [Vergleich mit Qwen](dialog-programs.md)
hatte die quantisierte Referenz 82 strenge Treffer und 39 weitere
richtige Ausdrücke mit reiner Markdown-Hülle. Bei den beiden neuen
NERVA-Läufen kommen keine solchen Fälle hinzu. Das ist ein enger
Syntaxbaumtest für Ausdrücke aus einem Namen, einer Operation
und einer Zahl. Eine allgemeine Gleichwertigkeit folgt daraus nicht.

## Wie stabil bleibt ein Ergebnis beim Weitertrainieren?

Die Auswertung der Zwischenstände ist explorativ und verwendet die
CPU. Die letzten Zeilen je Plan sind Kontrollwiederholungen des
aus der letzten Trainingsdatei exportierten Graphen. Beide Exporte
stimmen byteweise mit dem jeweiligen direkten Export überein.

| Plan und Epoche | Kombi | Reihenfolge | Wortlaut | Namen | Zahlen | Summe | Weitere | Gemeinsame | CPU s / RSS KiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Gekoppelt [6](dialog-wording/linked-e6-16463.json.gz) |179|223|113|0|29|544|56|65|40,49 / 47512|
| [12](dialog-wording/linked-e12-16463.json.gz) |211|216|157|0|36|620|60|75|40,99 / 47644|
| [18](dialog-wording/linked-e18-16463.json.gz) |230|237|136|0|57|660|75|79|40,97 / 47188|
| [24](dialog-wording/linked-e24-16463.json.gz) |232|237|101|0|47|617|83|75|39,70 / 47328|
| Variabel [6](dialog-wording/crossed-e6-16463.json.gz) |216|233|204|0|23|676|75|84|39,42 / 47544|
| [12](dialog-wording/crossed-e12-16463.json.gz) |193|208|207|0|28|636|63|78|38,44 / 47588|
| [18](dialog-wording/crossed-e18-16463.json.gz) |217|234|225|0|40|716|65|90|38,76 / 48008|
| [24](dialog-wording/crossed-e24-16463.json.gz) |167|217|239|0|25|648|62|81|38,30 / 47580|

Im variablen Lauf verliert der Graph von Epoche 18 zu 24 bei neuen
Kombinationen 58 zuvor richtige Antworten und gewinnt acht neue.
Beim anderen Wortlaut gewinnt er 31 und verliert 17. Ab Epoche 12
ist die Struktur fest. Weitere Parameterupdates können damit
auch bei unverändertem Graphen vorangegangene Treffer kosten.
Die 90 von 160 in Epoche 18 sind ein nachträglich ausgewählter
Spitzenwert. Für diesen Stand ist ein [neuer Vergleich mit klarer
Ausgabevorgabe](dialog-instructions-protocol.md) festgelegt.

Auf GPU weichen je zwei von 1.536 freien Antworten von der
CPU-Wiederholung ab. Im variablen Lauf ist `n * 33` auf GPU gegenüber
korrektem `n * 3` auf CPU der einzige Unterschied in der Zahl der
Treffer. Bei den alten Graphen reproduziert die CPU die 1.280
ursprünglichen Antworten von `width` vollständig. Bei `varied`
wechselt eine falsche Zahl zu einer anderen falschen Zahl.

## Wieso fallen bislang alle neuen Namen durch?

Bei den unbekannten Namen erfüllen im gekoppelten Lauf 192 Antworten
die Ausdrucksgrammatik, im variablen 244. Jeder lesbare Ausdruck
enthält einen Namen aus dem Training. Beim variablen Lauf stimmt
bei 169 der 256 Anfragen die Operation und bei 217 die Zahl.
Die [Analyse der Ausgabeneuronen](../neural-dialog.md) verwendet
die echte Tokenzerlegung des Trainings. Sie prüft zusätzlich jede
mögliche alternative Zerlegung in schon einmal positiv gelernte
Zieltoken.

| Trainingsdatei | Texttoken mit positivem Ziel | Vorkommen ohne positives Ziel beim Kodieren aller acht Namen | Namen vollständig aus Zieltoken schreibbar |
|---|---:|---:|---:|
| Wechselnd |35|36/37|0/8|
| Auch zweistellig |36|36/37|0/8|
| Beide neuen Pläne, je |36|31/31|0/8|
| Neue Pläne mit reinen Bytes, je |40|4/53|4/8|

Die letzte Zeile ist eine Berechnung auf denselben Texten ohne
Zusammenführungen. Dazu wurde hier kein Modell trainiert.
In den neuen Plänen erscheinen 25 der 31 benötigten Vorkommen
in Fragen, alle 31 fehlen als positive Ziele. Das ist keine
Unmöglichkeitsaussage. Das Netz kann jedes Byte ausgeben und
erhält auch an den übrigen Ausgabeneuronen Gradienten.
Ein Test mit wechselnden Namen muss die Nützlichkeit von
zusätzlicher positiver Erfahrung erst zeigen.

## Budget und Wiederholung

Beide neuen Läufe haben 7.628.544 ungepolsterte Übergänge,
1.225.728 Zielentscheidungen, 6.048 Updates, 514 Tokenports
je Richtung und am Ende 1.220 Neuronen sowie 47.620 Synapsen.
Eine einzige Initialisierung reicht nicht für eine belastbare
Rangfolge der Pläne.

| Lauf | CUDA Training s | Max. RSS KiB | GPU Stichprobe MiB | Auswertung s / RSS KiB |
|---|---:|---:|---:|---|
| Gekoppelt |897,81|386160|554|CUDA 4,91 / 294540|
| Variabel |904,70|388620|458|CUDA 4,94 / 293204|
| Wechselnd, eingefroren | | | |CPU 44,95 / 44972|
| Auch zweistellig, eingefroren | | | |CPU 47,73 / 44964|

Die [Trainingsbefehle](dialog-wording-protocol.md) erzeugen je vier
Zwischenstände. Die folgenden Befehle werten das Archiv aus und
zeigen die Prüfung des Wortschatzes sowie einen CPU-Zwischenstand.

~~~sh
tools=docs/benchmarks/tools
for f in docs/benchmarks/dialog-wording/*.json.gz
do
  python3 -B "$tools/dialog_wording_runs.py" "$f"
done
dir="$WORDING/crossed-16463"
python3 -B "$tools/dialog_coverage.py" "$dir/train.tsv" 256
python3 -B "$tools/dialog_coverage.py" "$dir/train.tsv" 0
target/release/examples/neural_dialog freeze "$dir/snapshots/epoch-000018.nvs" /tmp/e18.nvt
python3 -B "$tools/dialog_wording_runs.py" /tmp/e18-check.json.gz \
  --label crossed-e18-16463 --checkpoint /tmp/e18.nvt
~~~

Bei [160 neuen Aufgaben mit zwei Ausgabehinweisen](dialog-instructions.md)
bricht die Leistung des zwischenzeitlich besten Graphen ein. Dort
prüfen wir auch, wie einzelne Ports den gewählten Operator beeinflussen.
