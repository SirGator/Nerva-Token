# Die frühe Wortgrenze weicht einem Reihenfolgefehler

Der Vergleich mit [drei Takten pro Zeichen](dialog-lexicon.md)
verfehlt das [vorab gesetzte Ziel](dialog-lexicon-speed-protocol.md).
Mit zwei Takten und verschiedenen Buchstaben im Training gelingen
**35 von 512** neuen Python-Ausdrücken. Bei **keinem von 256**
Paaren gelingen beide Schreibweisen. Bei der Kombination vertrauter
Begriffe wird die zweite Schwelle mit 213/256 erreicht.

## Was wird ausgegeben?

| Freie Ausgabe mit zwei Takten | Unterschiedliche Buchstaben | Verdopplungen im Training |
|---|---:|---:|
| Syntaktisch lesbar / 512 |485|372|
| Richtiger Name |35|0|
| Richtige Operation |482|371|
| Richtige Zahl |475|333|
| Richtiger Ausdruck |35|0|
| Beide Buchstaben vertauscht |36|1|
| Einer der Buchstaben verdoppelt |370|63|
| Nur ein einzelner passender Buchstabe |5|282|
| Identische Antwort bei beiden Richtungen / 256 |191|200|
| Kombination vertrauter Begriffe / 256 |213|223|
| Andere Reihenfolge vertrauter Satzteile / 256 |216|198|

In der ersten Spalte erscheinen 164-mal zwei Kopien des ersten und
206-mal zwei Kopien des zweiten Buchstabens. Unter den 448 Fragen,
bei denen beide Richtungen mit zwei einzelnen Token dargestellt
sind, gelingen 34 Einzelantworten. Eine reine Vorliebe für eine
bestimmte Reihenfolge könnte die 35 richtigen und 36 vertauschten
Namen mit erklären. Die [nächste Prüfung](dialog-mirror-protocol.md)
verändert den Zeitpunkt gemeinsamer Übung beider Richtungen.

## Einüben und Übertragen

Unter korrektem Antwortanfang zählen wir die Entscheidungen an
beiden Stellen einzeln und gemeinsam. Die Auswertung beschränkt
sich auf die Namen mit genau zwei Zeichen und zwei Token. Ein
richtiger zweiter Buchstabe unter dieser Vorgabe kann auch bei
falschem erstem Zeichen auftreten. Die Zahlen in Klammern
bezeichnen vollständige Ausdrücke samt Endsignal bei korrekt
vorgegebenem Präfix jeder Entscheidung.

| Material | Epoche | Erstes | Zweites | Beide (gesamte Folge) | Leerzeichen oder `[` als zweites |
|---|---:|---:|---:|---:|---:|
|Verschiedene, geübt / 2455|6|1051|879|97 (62)|747|
| |12|1132|1073|170 (131)|447|
| |18|1185|1219|238 (191)|172|
|Verschiedene, neu / 480|6|210|204|23 (19)|88|
| |12|216|223|17 (17)|53|
| |18|211|248|35 (35)|19|
|Verdoppelt, geübt / 2380|6|2368|1950|1949 (1226)|427|
| |12|2380|2346|2346 (1758)|33|
| |18|2380|2349|2349 (1794)|31|
|Verdoppelt, neu / 480|6|240|25|0 (0)|430|
| |12|228|25|1 (1)|425|
| |18|224|25|0 (0)|426|

Bei geübten unterschiedlichen Zeichen sinkt die Häufigkeit eines
frühen Übergangs zum Rest des Ausdrucks von 2.216 mit drei Takten
auf 172. Ein vollständiger korrekter Name steigt von 0 auf 238.
Trotzdem ist die Übungsaufgabe selbst noch weitgehend ungelöst.
Das [Kopieren eines unmittelbar zuvor präsentierten Namens](dialog-words-speed.md)
und die Anwendung nach einem deutschen Auftrag haben verschiedene
Anforderungen an Zeit und Kontext.

## Aufwand und Reproduktion

Gleicher Start 16464, 18 Epochen, 4.536 Updates, 514 Eingangs- und
Ausgangszellen, 1.220 Neuronen und 47.620 Synapsen zum Schluss.
Mit verschiedenen Buchstaben 5.805.756 Übergänge und 963.486
Lernziele, mit Verdopplungen 5.803.056 und 962.136. Die Laufzeit
auf der RTX 3060 ist mit kürzerer Reizdauer gesunken. Die Läufe
belegen keine Streuung über unabhängige Startgraphen. Die Werte
sind Sekunden, maximaler Prozess-RSS in KiB sowie der abgetastete
GPU-Speicher in MiB beim Training. Für die Zwischenstände ist die
Summe der drei Prüfungen ohne Export angegeben.

| Training | Training s / RSS / GPU | Freie Ausgabe s / RSS | Zwischenstände s / RSS |
|---|---|---|---|
|Verschiedene|[349,95 / 370128 / 490](dialog-lexicon/t2-pair-16464.json.gz)|5,59 / 298552|[66,78 / 298868](dialog-lexicon/growth-t2-pair.json.gz)|
|Verdoppelt|[348,45 / 373136 / 490](dialog-lexicon/t2-twin-16464.json.gz)|5,35 / 297028|[65,87 / 299292](dialog-lexicon/growth-t2-twin.json.gz)|

~~~sh
tools=docs/benchmarks/tools
d=docs/benchmarks/dialog-lexicon
for v in twin pair
do
  src="$d/t2-$v-16464.json.gz"
  python3 -B "$tools/dialog_lexicon.py" "$src"
  python3 -B "$tools/dialog_prefix_growth.py" "$src" "$d/growth-t2-$v.json.gz"
done
~~~

Für die Wiederholung im [bisherigen Ablauf](dialog-lexicon.md)
bei `dialog_lexicon.py` zusätzlich `--ticks 2` angeben.

Das [gemeinsame Üben vertauschter Namen](dialog-mirror.md) verbessert
den vollständigen Paarwert in diesem Versuch ebenfalls nicht.
