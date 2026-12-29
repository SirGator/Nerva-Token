# Die Reihenfolge der Erfahrungen verändert die Bindung eines Werts an einen Namen

**180 von 240 neuen Achtergruppen** bestehen die Graphen nach einer
ersten Übungsphase mit unterschiedlichen Eigenschaften. Werden
genau dieselben Batches gemischt, gelingen **4 von 240**. Der
[vorab festgelegte Reihenfolgevergleich](dialog-words-binding-protocol.md)
ist bestanden. Die separate Zuverlässigkeitsgrenze wird verfehlt.
15 der 20 Graphen erfüllen beide Anforderungen an Übung und
Transfer. Gefordert waren 16.

## Was muss der Graph lernen?

Die sechs Eingabezeichen `A1B2?A` sollen zur Ausgabe `1.` führen.
Wir wechseln die Werte zu `A2B1?A` und erwarten `2.`. Für jedes
geordnete Paar fragen wir beide Namen in allen vier Belegungen ab.
Gleiche Werte sind erlaubt. Dadurch genügt es weder, bloß die letzte
Eigenschaft auszugeben, noch, die jeweils andere Eigenschaft als
Gegenteil zu definieren. Ein einzelner Name ist ein zuvor geübter
Buchstabe. Die beiden Namen kamen im Training nie miteinander vor,
auch nicht in umgekehrter Reihenfolge.

Jeder Versuch beginnt mit einem frischen Zustand. Ein Zeichen
aktiviert genau eine Eingangszelle. Zwei Takte pro Zeichen und ein
weiterer freier Takt vor der ersten Antwort. Alle elf Ausgangszellen
konkurrieren. Die erste Wahl wird wieder eingespeist. Auch der Punkt
muss richtig sein. Geprüft werden diese zwei Entscheidungen. Während
der Berechnung kennt das Netz weder eine Namensgrenze außerhalb des
sichtbaren Stroms noch die richtige Rolle. Es gibt keine
Nachschlagetabelle und keinen zusätzlichen Klassifikator.

## Unabhängige Prüfung der Trainingsreihenfolge

Startgraphen 16568 bis 16587, je 18 geübte und zwölf neue
gerichtete Paare. Wir halten die Namenhäufigkeit je Position
ausgeglichen. Die ersten drei Varianten erhalten bis auf die
Reihenfolge dieselben 2.160 Batches mit je 24 Folgen.
`Früh` sieht anfangs nur verschiedene Eigenschaften, ab Update
1.081 alle Belegungen. `Spät` vertauscht diese Hälften.
`Gemischt` permutiert die Batches. `Gleichverteilt` sieht von Anfang
bis Ende alle Belegungen gleich häufig. Es gibt weder Wachstum noch
eine Änderung der Lernregeln zwischen den Bedingungen.

| Reihenfolge | Geübt, alle acht / 360 | Neue Antworten / 1920 | Neu, alle acht / 240 | Beide Reihenfolgen, alle 16 / 120 | Zuverlässige Graphen / 20 |
|---|---:|---:|---:|---:|---:|
| Früh |304|1839|180|86|15|
| Gemischt |7|1443|4|1|0|
| Spät |1|1431|0|0|0|
| Gleichverteilt |0|1444|2|0|0|

Früh verbessert sich gegenüber Gemischt in 18 Starts, in zweien
gibt es Gleichstand. Die vorab geforderte Differenz war 48 Gruppen
bei mindestens 15 Verbesserungen. Gemessen wurden 176. Sieben
Graphen lösen alle zwölf neuen Gruppen. Zwei lösen keine. Die
Zuverlässigkeitsprüfung verlangt pro Graph mindestens acht neue
und 17 geübte vollständige Gruppen. Die 1.920 Einzelantworten
sind innerhalb jedes Graphen abhängig.

## Entwicklung der Teilfähigkeiten

Im Verlauf von Früh kippt die Antwort für gleiche Werte zunächst
in die falsche Richtung. Eine gute Zwischenleistung auf verschiedenen
Eigenschaften reicht nicht zur Vorhersage des Endergebnisses.

| Updates | Verschiedene Werte, erster Name / 480 | Zweiter Name / 480 | Gleiche Werte / 960 | Vollständige neue Gruppen / 240 |
|---:|---:|---:|---:|---:|
|540|317|272|50|0|
|1080|460|439|0|0|
|1620|383|416|959|143|
|2160|429|453|957|180|

Bei Update 1.080 lösen die Starts 16571 und 16582 sämtliche 72
geübten und 48 neuen Fragen mit verschiedenen Werten. Nach
2.160 Updates lösen sie keine vollständige neue Gruppe. Der Start
16583 steigt von null vollständigen neuen Gruppen bei Update 1.620
auf zehn am Ende. Die Auswertung nutzt ausschließlich den letzten
Stand für die Entscheidung.

In Gemischt stimmen am Ende alle 960 Antworten mit gleichen Werten,
bei verschiedenen Werten dagegen nur 236/480 für den ersten und
247/480 für den zweiten Namen. Die [mathematische Kontrolle](https://github.com/SirGator/NERVA_Math/blob/main/docs/context-binding.md)
erklärt, wie sich bereits 1.440 Treffer ohne Nutzung der Frage
erzielen lassen. Ein unbekanntes Wort ohne inhaltlichen Hinweis
erhält hier keine willkürliche Zielbedeutung.

## Wie die Vorübung ausgewählt wurde

Die folgenden Zahlen stammen aus drei separaten Entwicklungsgraphen
16530 bis 16532. Zuerst trainierten wir unterschiedliche Aufgaben
einzeln, mit 2.160 Updates und einer festen Topologie aus 54 Zellen
und 945 Kanten. Bei `A1B2?A` erfragt der Positionsversuch immer
die Position von A. Beim Bindungsversuch ist der aktuelle Wert von A
gesucht. Bei `A2B1?A` unterscheiden sich die Ziele. Die verschiedenen
Lernziele werden hier in getrennten Graphen untersucht.

| Lernziel | Beispiel | Treffer neu, nach zwei Takten ohne Pause | Mit einem weiteren Takt |
|---|---|---:|---:|
| Name an erster oder zweiter Stelle | `AB?A → 1.` |36/72|72/72|
| Position trotz weiterer Werte | `A2B1?A → 1.` |144/288|288/288|
| Wert bei vorgegebener Position | `A2B1?1 → 2.` |216/288|288/288|
| Wert zum abgefragten Namen | `A2B1?A → 2.` |216/288|213/288|
| Selbe Bindung ohne `?` | `A2B1A → 2.` |216/288|209/288|

Die Positionsaufgabe mit zwei verschiedenen Namen kann auch durch
Vergleich mit nur einem zuletzt genannten Namen gelöst werden.
Sie belegt kein allgemeines Positionsverständnis. Bei der Bindung
helfen zwei freie Takte allein wenig (220/288, keine vollständige
neue Gruppe). Die Variante mit Strukturentwicklung und einem
freien Takt erreicht 218/288 und zwei vollständige Gruppen. Bei
ausschließlich unterschiedlichen Werten in der Übung treffen die
festen Graphen 142/144 verschiedene und 0/144 gleiche Belegungen.
Das motivierte den Wechsel während des Trainings.

| Vorübung vor den gleichverteilten Belegungen | Geübt / 432 | Neu / 288 | Vollständig neu / 36 |
|---|---:|---:|---:|
| Keine |316|215|0|
| 540 Updates unterschiedliche Werte |349|221|4|
| Dieselben Batches in zufälliger Folge |316|212|0|
| Unterschiedliche Werte zuletzt |318|216|0|
| Stufenweise Verringerung des Anteils |372|226|6|
| 1080 Updates unterschiedliche Werte |432|278|28|
| 540 Updates Position mit Werten |386|246|14|
| 540 Updates Wert nach Position |423|268|19|
| 540 Updates Position ohne Werte |333|220|0|

Die durchgehend gleichverteilte Bedingung verwendet hier fortlaufend
neue Permutationen. Bei der ersten isolierten Bindungsaufgabe
wiederholt sich dieselbe Folge nach jeweils 540 Updates. Die drei
Graphen der Entwicklung waren bei der folgenden Prüfung ausgeschlossen.

## Ressourcen und Wiederholung

Pro Graph 51.840 Folgen und 103.680 überwachte Entscheidungen. Das
volle Format benötigt 362.880 Übergänge, mit einem freien Takt
insgesamt 777.600 Netzwerktakte. Ohne Fragezeichen sind es 311.040
Übergänge, ohne beide Eigenschaften 259.200. Die Vorübung ohne
Werte verkürzt nur das erste Viertel. Ein eingefrorener Graph der
Bestätigung benötigt 61.241 Byte als Datei. Bis zu fünf Prozesse
parallel auf dem Ryzen 9 7900X. CPU-Sekunden sind summiert,
Prozess-RSS ist das jeweilige Maximum.

| Archiv | Graphen | Training CPU-s | Auswertung CPU-s | Export CPU-s | RSS KiB |
|---|---:|---:|---:|---:|---:|
|[Einzelaufgaben](dialog-words/binding.json.gz)|72|782,19|7,12|0,56|39604|
|[Vorübungen](dialog-words/warm.json.gz)|27|276,08|2,86|0,20|40704|
|[Prüfung](dialog-words/confirmation.json.gz)|80|816,68|8,35|0,59|41928|

~~~sh
tools=docs/benchmarks/tools
data=docs/benchmarks/dialog-words
python3 -B "$tools/dialog_word_binding.py" "$data/binding.json.gz"
python3 -B "$tools/dialog_word_curriculum.py" "$data/warm.json.gz"
python3 -B "$tools/dialog_word_binding_check.py" "$data/confirmation.json.gz"
python3 -B -m unittest discover -s "$tools" -p 'test_dialog_word_binding.py'
cargo build --release --locked --example neural_dialog --features checkpoint
bin=target/release/examples/neural_dialog
root=$(mktemp -d)
python3 -B "$tools/dialog_word_binding_check.py" "$root/test.gz" --train "$root/run" --binary "$bin"
printf '2\t443141323f44\n2\t443241313f44\n' | "$bin" raw "$root/run/first/16568/model.nvt" --response-wait 1
~~~

Die letzte Zeile prüft `D1A2?D` und `D2A1?D` mit dem ersten
Prüfgraphen. Ausgegeben werden `1.` und `2.`.

Die [Eingriffe an den eingefrorenen Graphen](dialog-words-interactions.md)
prüfen die erste Entscheidung vor und nach dem Löschen kurzfristiger Zustände.

Bei [zwei bisher unbekannten Namen](dialog-words-names.md) wird
aus der bekannten Aufgabe ein Test der Buchstabenreihenfolge.
