# Welche Übung ermöglicht zwei gleichzeitige Zuordnungen?

**Die längere direkte Übung löst in den drei Entwicklungsgraphen alle
396 neuen Gruppen.** Bei gleicher Zahl an Updates fallen andere
Übergänge zwischen Gleichheit und Zuordnung schwächer aus.
Die Datenmenge allein erklärt den Befund nicht. Nach einem
[gesonderten Prüfplan](dialog-words-extended-protocol.md) werden
die stärksten Bedingungen an neuen Starts untersucht.

## Was muss der Graph lernen?

Beispielsweise wird `AB1|BA2?AB` mit `1.` und `AB1|BA2?BA` mit
`2.` beantwortet. Beide Eigenschaften ändern sich unabhängig und
beide Namen werden abgefragt. Für eine vollständige Gruppe müssen
alle acht Antworten einschließlich des Punkts stimmen. Pro Start
kommen 18 geübte und zwölf neue Namen aus sechs Zeichen vor, beide
Orientierungen sind stets demselben Teil zugeordnet. Damit gibt es
306 geübte und 132 neue geordnete Paare. Wir betrachten durchgängig
dieselben drei Graphen 16530 bis 16532. Die folgenden Vergleiche
dienen der Erkundung.

## Zeit, Zellupdate und Struktur

In der [Ausgangsübung](dialog-words-names.md) enthalten die ersten
1.224 Updates ausschließlich verschiedene Eigenschaften, die
folgenden 1.224 alle Belegungen. Die Referenz ergibt bei allen
vier Messungen dieselben Prüfsummen der Graphen und dieselben
Antworten wie der frühere Lauf. `T+P` bezeichnet T Takte je Zeichen
und P weitere Takte ohne Reiz vor der ersten Antwort.

| Variante | Geübt / 918 | Neue Antworten / 3168 | Vollständig / 396 | Davon Umkehrungen / 36 |
|---|---:|---:|---:|---:|
| 2+1 Referenz |755|3038|324|0|
| 1+2 |864|3081|361|1|
| 2+2 |802|3047|323|0|
| 2+4 |837|3085|349|0|
| 3+0 |750|2929|233|0|
| 3+1 |864|3033|309|0|
| 4+0 |847|3009|295|0|
| 2+1 ohne Zellupdate-Gate |248|2530|55|0|
| 2+1 ohne synaptisches Schreiben |733|3025|309|0|
| 2+1 Gedächtnisfaktor 0,65 |761|3022|303|0|
| 2+1 Zellupdate startet mit −1, 4, −0,5 |7|2391|0|0|
| 2+1 mit Strukturentwicklung und Oja |691|2968|287|4|

Bei 1+2 gelingen alle 360 neuen Gruppen ohne Umkehrungen und
eine mit Umkehrung. Von den 54 geübten Umkehrungen gelingt keine.
Der Vergleich von 1+2 mit 2+1 ändert die Länge der einzelnen Reize
und die Wartezeit. Eine einzelne Ursache ist nicht isoliert.

## Mehr Wiederholungen derselben Aufgabe

Wir verlängern die gesamte Übung auf 4.896 Updates bei 2+1.
Die ersten 2.448 enthalten dieselben Beispiele wie die Referenz,
jetzt mit späteren Phasenwechseln. Die Graphen der gleichen Größe
stimmen innerhalb dieser Serie in den ersten vier Exporten überein.
Danach üben wir alle Belegungen, mit kontrollierter Häufigkeit von
Umkehrungen. Das natürliche Verhältnis ist 1/17 der geübten Paare.

| Anteil in der zweiten Hälfte | Neue Gruppen zur Hälfte / 396 | Am Ende | Geübte Umkehrungen am Ende / 54 | Neue Umkehrungen / 36 |
|---|---:|---:|---:|---:|
|1/17|317|327|0|0|
|3/17|317|331|0|0|
|5/17|317|314|0|0|
|9/17|317|318|5|0|
|3/17, ganze Batches gemischt|317|332|0|0|
|3/17, alle Umkehrungen zuerst|317|318|0|0|
|3/17, alle Umkehrungen zuletzt|317|0|3|0|
|1/17, 48 innere Zellen|292|311|0|0|
|3/17, 48 innere Zellen|292|313|0|0|

Die letzte ausschließliche Übung von Umkehrungen zerstört die
vollständigen neuen Gruppen. Die drei Anordnungen mit 3/17 und
die gewöhnlich gemischte Variante enthalten genau dieselben
Beispiele. In der breiteren Variante steigen zusätzlich der
Grad und die Zahl der Kanten von 945 auf 1.711.

## Von der Gleichheit zur Zuordnung

Mit 1+2 teilen wir 4.896 Updates in vier Abschnitte mit jeweils
1.224 Updates. Ein Buchstabe in der folgenden Tabelle bezeichnet
eine Übungseinheit und taucht nicht als Steuersignal im Graphen auf.

* E und N bilden die [Gleichheitsübung](dialog-words-equality.md).
  Zunächst dient nur die Umkehrung als Gegenbeispiel, danach kommen
  auch Unterschiede an einer Stelle dazu.
* X und U üben die Zuordnung mit allen Namenspaaren. X verwendet
  verschiedene Eigenschaften, U alle Belegungen.
* R und S üben die Zuordnung mit verschiedenen Eigenschaften.
  R enthält nur Umkehrungen. S enthält zur Hälfte Umkehrungen und
  zur Hälfte Namenspaare mit einem gleichen Buchstaben an derselben Stelle.

Die Spalten zu Gleichheit zeigen vollständig beurteilte neue Namen
nach jeweils zwölf Vergleichen. Die Aufgabe bleibt bei der Prüfung
jeder Variante gleich. Bei XXUU wurden keine Gleichheitsfragen geübt.

| Übung | Gleichheit nach 2448 / 36 | Am Ende / 36 | Geübte Zuordnungen / 918 | Neue Antworten / 3168 | Neue Gruppen / 396 | Umkehrungen / 36 |
|---|---:|---:|---:|---:|---:|---:|
|XXUU|0|0|918|3168|396|36|
|RSXU|0|0|864|3095|359|0|
|ENXU|36|0|660|2980|284|0|
|ENXU durchmischt|1|4|448|2865|198|0|
|E mit X, dann N mit U|0|24|598|2907|255|20|
|E, halbes N, Rest von N mit X, U|13|0|494|2832|214|11|
|E, dann N mit X, U|36|0|852|3138|370|24|
|ERXU|0|0|699|2974|276|0|
|ENRU|36|0|607|2965|262|0|
|ENRU, halbes N zusammen mit R|25|0|553|2956|251|4|
|ENSU|36|0|641|2990|288|1|
|ENXU, Zusatzzeichen nach jedem Namen|36|0|827|3079|348|0|

Bei XXUU steigt die Zahl neuer vollständiger Gruppen von null nach
der Hälfte auf 386 nach 3.672 Updates und 396 am Ende. Bis zur Hälfte
fehlen sämtliche Übungen mit gleichen Eigenschaften. Bei ENXU mit
gemischtem Mittelteil gelingen nach 3.672 Updates noch 36 vollständige
Gleichheitsentscheidungen und keine vollständige Zuordnungsgruppe.
Beim letzten Stand kehrt sich dieses Bild um.

Der direkte Aufgabenerfolg erfordert hier keine vorherige gesonderte
Übung der Gleichheitsfrage. Ein Fehlschlag bei einer getrennten
Gleichheitsfrage erlaubt daher keinen Schluss auf die Abwesenheit
von Reihenfolgeinformation. Bei den gemischten Aufgaben gibt es
zusätzlich einen Zielkonflikt zwischen den beiden Antwortfunktionen.

## Nachprüfung und Kosten

| Archiv | Graphen | Training CPU-s | Ausgabe CPU-s | Export CPU-s | Höchster RSS KiB |
|---|---:|---:|---:|---:|---:|
|[Taktung](dialog-words/dynamics.json.gz)|36|869,18|103,82|0,29|46904|
|[Wiederholung](dialog-words/focus.json.gz)|27|1308,09|160,20|0,47|64308|
|[Übergang](dialog-words/transition.json.gz)|36|666,28|98,67|0,55|87988|

Die kurze Serie umfasst pro Graph 58.752 Folgen, 117.504 Zielzeichen
und 646.272 Übergänge. Bei Verdopplung der Dauer verdoppeln sich
Folgen und Zielzeichen. Die Zahl der Übergänge beträgt 1.292.544
bei durchgängiger Zuordnung, 998.784 bei zwei Abschnitten mit
Gleichheit, 1.145.664 bei einem und 1.292.544 mit Zusatzzeichen.
Die Taktzahl ist T mal Übergänge plus P mal Folgen. Die meisten
Graphen haben 54 Zellen. Mit Strukturentwicklung enden sie bei 85
Zellen und 1.304 bis 1.312 Kanten. Gemessen auf dem Ryzen 9 7900X.

~~~sh
tools=docs/benchmarks/tools
d=docs/benchmarks/dialog-words
python3 -B "$tools/dialog_word_dynamics.py" "$d/names.json.gz" "$d/dynamics.json.gz"
python3 -B "$tools/dialog_word_focus.py" "$d/focus.json.gz"
python3 -B "$tools/dialog_word_transition.py" "$d/transition.json.gz"
python3 -B -m unittest discover -s "$tools" -p test_dialog_word_transition.py
cargo build --release --locked --example neural_dialog --features checkpoint
root=$(mktemp -d)
bin=target/release/examples/neural_dialog
python3 -B "$tools/dialog_word_dynamics.py" "$d/names.json.gz" "$root/dynamics.gz" \
  --binary "$bin" --train "$root/dynamics"
for name in focus transition
do
  python3 -B "$tools/dialog_word_$name.py" "$root/$name.gz" \
    --binary "$bin" --train "$root/$name"
done
~~~
