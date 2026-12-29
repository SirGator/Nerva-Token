# Kurze Python-Ausdrücke aus einer deutschen Anweisung

Der [vorab festgelegte Versuch](dialog-programs-protocol.md) fragt
nach einem einzelnen Ausdruck mit Namen, Operation und Zahl. In der
gemeinsamen Stichprobe gibt es je vier Fragen für jede der acht
Operationen und fünf Aufgabenarten. Ein ausführbarer Befehl, eine
Zuweisung und eine Antwort mit Markdown gelten im Hauptwert als Fehler.

## Lokale Referenz

Die [quantisierte Qwen-Referenz](assistant-reference.md) erfüllt die
strenge Vorgabe in **82 von 160 Fällen**. Die übrigen Antworten
sind nicht alle inhaltlich falsch. In 39 weiteren Fällen enthält
die Antwort nur den richtigen Ausdruck in einem Markdown-Codeblock
oder in einfachen Backticks. Diesen zusätzlichen Wert haben wir nach
Sichtung der Antworten eingeführt. Er ändert den Hauptwert nicht.
Die gleiche Auswertung gilt für alle Modelle.

| Änderung | Aufgaben | Korrekt | Davon wortgleich | Weitere nur in Markdown |
|---|---:|---:|---:|---:|
| Neue Kombination |32|16|16|5|
| Andere Reihenfolge |32|15|15|6|
| Anderer Wortlaut |32|14|14|14|
| Neuer Variablenname |32|17|17|7|
| Zwei Ziffern |32|20|20|7|

Ein Ausdruck bei anderem Wortlaut hat den richtigen Operator und
Operanden, jedoch einen falschen Namen. Eine Ausgabe zur zweistelligen
Zahl erreicht die Längengrenze. 83 von 160 rohen Ausgaben lassen sich
in der engen Ausdrucksgrammatik auswerten. Keinerlei Ausführung.

| Formathinweis in der Frage | Anzahl | Korrekt | Weitere nur in Markdown |
|---|---:|---:|---:|
| Gib nur den Ausdruck aus. |45|28|7|
| Eine Zeile genügt. |39|0|18|
| Antworte nur mit dem Ausdruck. |44|40|0|
| Nur ein Python-Ausdruck, bitte. |32|14|14|

„Eine Zeile genügt“ lässt auch andere Antwortformen zu. Hier misst
der Test zusätzlich, wie gut ein Modell die verdeckte Erwartung
des Trainingskorpus trifft. Der Wortlaut der eigentlichen Aufgabe
wechselt mit der Formatbitte. Der Unterschied lässt sich daher keiner
einzelnen Formulierung kausal zuschreiben.

Der [CPU-Lauf](dialog-programs/qwen.json.gz) benötigte 480,53 s
einschließlich Serverstart, maximal 29.641.368 KiB RSS. Die
[Auswertung](tools/dialog_program_runs.py) prüft beim Wiederholen
die Fälle gegen die vorab festgelegte Stichprobe.

~~~sh
python3 -B docs/benchmarks/tools/dialog_program_runs.py docs/benchmarks/dialog-programs/qwen.json.gz
~~~

## Direkte neuronale Ausgabe nach gleichem Training

Die beiden Trainingsläufe sehen je 3.298.176 Übergänge, 580.608 Ziele
und 3.024 Updates. Der Graph 16459 hat anfangs 479 feste Tokenpaare
von Eingabe und Ausgabe, 160 Kernzellen und 43.915 Synapsen.
Beide enden nach drei Phasen mit 1.150 Neuronen und 44.645 Synapsen.
[Fest](dialog-programs/fixed.json.gz) wiederholt jede Ausgangsfrage
dreimal. [Wechselnd](dialog-programs/varied.json.gz) rotiert jeweils
die drei Sätze. Die verwendeten Wörter und Ziele stimmen paarweise
überein. Alle Ausgaben stammen aus den jeweiligen Ausgabeneuronen.

### Gleiche 160 Anweisungen für alle drei Modelle

| Aufgabe | Anzahl | Fest | Wechselnd | Qwen strikt | Qwen einschließlich Markdown |
|---|---:|---:|---:|---:|---:|
| Neue Kombination |32|1|32|16|21|
| Andere Reihenfolge |32|0|32|15|21|
| Anderer Wortlaut |32|0|0|14|28|
| Neuer Variablenname |32|0|0|17|24|
| Zwei Ziffern |32|0|0|20|27|
| Insgesamt |160|1|64|82|121|

Bei den beiden direkten Modellen ändert die zusätzliche
Markdown-Auswertung keinen Treffer. Trainingsumfang und mögliche
Vorbelastung der Referenz sind unbekannt. Die beiden direkten
Graphen sind auf die acht Aufgaben und ihren Wortlaut spezialisiert.

### Vollständige Entwicklungsmessung

Pro Zeile und Modell 256 Fragen. Die Spalten nach den Treffern zählen,
wie oft der Syntaxbaum den erwarteten Namen, Operator oder Operanden
enthält. Auch dabei gehen Antworten außerhalb der erlaubten Grammatik
als Fehlschläge ein.

| Aufgabe | Lauf | Vollständig | Name | Operator | Zahl | Auswertbar | Am Längenlimit |
|---|---|---:|---:|---:|---:|---:|---:|
| Kombination | Fest |19|63|251|196|252|0|
| Kombination | Wechselnd |256|256|256|256|256|0|
| Reihenfolge | Fest |1|26|38|38|103|18|
| Reihenfolge | Wechselnd |256|256|256|256|256|0|
| Wortlaut | Fest |0|38|32|8|125|16|
| Wortlaut | Wechselnd |0|0|0|1|1|0|
| Name | Fest |0|0|242|230|256|0|
| Name | Wechselnd |0|0|256|256|256|0|
| Zwei Ziffern | Fest |0|86|208|0|242|0|
| Zwei Ziffern | Wechselnd |0|256|256|0|256|0|

Alle vollständigen Treffer sind wortgleich. Es gibt keine ungültige
UTF-8-Ausgabe. Die wechselnde Folge erreicht die beiden festgelegten
Schwellen bei unbekannter Reihenfolge mit 256 Treffern und einem
Vorsprung von 255. Die getrennte Schwelle für neue Formulierungen
verfehlt sie. Hier enden 228 Antworten sofort. Bei zweistelligen
Operanden gibt sie in allen 256 Fällen eine einzelne Ziffer aus,
in 251 Fällen eine der beiden gegebenen Ziffern. In allen 256
Aufgaben mit unbekannter Variable setzt sie einen Namen aus dem
Training ein. Die zugehörigen Operatoren und Zahlen sind korrekt.

Die Leistung bei neuen Kombinationen kann mit diesem einzelnen
Startgraphen allein nicht über Initialisierungen verallgemeinert
werden. Beide Gruppen mit 256 Treffern nutzen dieselben 256
Zielausdrücke. Der nächste Vergleich muss prüfen, ob der Graph bei
größerer Vielfalt die Felder über den trainierten Wertebereich hinaus
übertragen kann und dabei die alten Leistungen erhält.

| Lauf | Training CUDA s | RSS KiB | GPU Stichprobe MiB | 1.280 Antworten CUDA s | RSS KiB | Verlust letzte 189 Updates |
|---|---:|---:|---:|---:|---:|---:|
| Fest |389,01|366.508|394|4,04|291.332|0,41360|
| Wechselnd |386,63|365.672|394|3,93|292.552|0,00169|

Das [Protokoll](dialog-programs-protocol.md) enthält den vollständigen
Aufruf. Die Laufzeiten am gemeinsam genutzten PC umfassen das Laden des
jeweiligen Graphen. Zeiten von GPU und CPU sind keine Messung bei
gleicher Hardwareauslastung.

~~~sh
for variant in fixed varied qwen
do
  python3 -B docs/benchmarks/tools/dialog_program_runs.py "docs/benchmarks/dialog-programs/$variant.json.gz"
done
~~~

Die [Folgeuntersuchung zu anderen Formulierungen](dialog-wording.md)
vergleicht zwei neue Datenpläne und die Stabilität der Treffer
während aller drei Trainingsphasen.
