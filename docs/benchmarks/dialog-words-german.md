# Neue Namen in zwei kurzen deutschen Sätzen

**Kann der Graph aus einem Hinweis die passende Fortsetzung ableiten?**
Bei `Kolu ist ein Hund. Lira ist ein Wolf. Kolu ` soll das Netz
`bellt.` schreiben. Bei vertauschten Tieren soll es `heult.`
schreiben. Beide Namen sind für den betreffenden Graphen neu.
Bei den drei Entwicklungsstarts entstehen 185/396 vollständig
richtige Gruppen mit einem Takt je Zeichen und 259/396 mit zwei
Takten. Bei gleicher erster Silbe gelingt die zweite Variante in
nur einer von 36 Gruppen.

Diese Sätze sind synthetisch und folgen einem festen Satzbau.
Hund und Wolf legen in der Testwelt unterschiedliche Verben fest.
Die Übung untersucht die Übertragung einer erlernten Zuordnung auf
neue Namen. Sie prüft weder freies Deutsch noch biologisches Wissen.

## Drei getrennte Fähigkeiten

1. **Ohne Hinweis.** Auf `Kolu ` allein sind beide Fortsetzungen
   möglich. Jede Antwort wird gegen beide Belegungen gewertet.
   Maximal ein Treffer je Name ist möglich. Der Test verlangt keine
   erratene Eigenschaft. Er trainiert auch kein Wort für Unwissen.
2. **Bekannte Operation.** Den Vergleich neuer Zeichenfolgen können wir
   [separat testen](dialog-words-equality.md). Ein neuer Name kann
   wiedererkannt werden, ohne dass seine Tierart bekannt ist.
3. **Mit Hinweis.** Alle vier Belegungen zweier Namen mit Hund und
   Wolf und beide Fragen bilden eine Gruppe. Erst wenn der Graph
   alle acht Verben einschließlich des Punkts frei erzeugt, zählt
   die Gruppe als gelöst. Ein zusätzlicher Test verwendet nur eine
   Aussage mit einem Namen und beide Tierarten.

Die Eingabe enthält weder das Zielverb noch eine Markierung des
richtigen Namens. Ein fester Port je Zeichen, 36 Eingänge, 32 innere
Zellen und 36 Ausgänge, insgesamt 2.220 Synapsen. Der Graph arbeitet
durchgehend vom ersten Zeichen bis zum letzten selbst erzeugten
Zeichen. Das Netz erzeugt genau sechs Zeichen. Außer der Länge kennt
die Inferenz keine Einschränkung der Ausgabe. Zwischen unabhängigen
Fragen beginnt eine neue Folge.

## Lernverlauf

Die sechs bekannten Silben ne, li, lu, ko, me und ra bilden Namen wie
Neli und Luko. Pro Start (16530–16532) gehören 18 Namen zum Training
und zwölf ausschließlich zur Prüfung. Beide Silbenreihenfolgen bleiben
im selben Teil. Aus zwölf Namen entstehen 132 geordnete Paare.
Der Prüfer rekonstruiert die Aufteilung und jede Trainingsfolge.

Im Grundlauf werden zunächst 2.448 Updates lang nur Paare mit
verschiedenen Tieren geübt. Dann folgen 2.448 Updates mit allen
Belegungen. Der gemischte Arm ordnet exakt dieselben Batches neu.
Bei der Einzelübung entfallen die ersten 2.448 Updates auf einzelne
Namen, dann folgen 1.224 mit verschiedenen Tieren und 1.224 mit
allen Belegungen. Die Zahl der Übergänge ist dabei geringer.

| Variante | Neue Gruppen nach 2448 / 396 | Nach 3672 | Nach 4896 | Richtige Verben am Ende / 3168 | Ein Name, beide Tierarten / 36 |
|---|---:|---:|---:|---:|---:|
| Deutsche Sätze, 1 Takt |0|159|185|2811|17|
| Deutsche Sätze, 2 Takte |0|226|259|2974|32|
| Dieselben Batches gemischt, 1 Takt |146|202|192|2793|16|
| Einzelübung zuerst |0|0|9|2273|10|
| Buchstaben als Namen, `AB ist ein Hund. ` |4|108|136|2631|19|
| `Neli: Hund. ` |4|193|178|2864|0|
| `NeliH.` |0|360|362|3113|19|
| `ABH.` |0|370|372|3117|24|

Die Einzelübung löst nach 2.448 Updates 34/36 Fälle mit einem neuen
Namen. Nach dem Wechsel zur Doppelaufgabe sind es 0/36, am Ende
10/36. Die frühen Erfolge mit einem Namen reichen für die
Doppelaufgabe hier kaum aus. Die Vorübung ersetzt einen Teil des
Trainings mit zwei Namen. Ein isolierter Effekt der Reihenfolge
lässt sich daraus nicht ableiten.

Bei fehlendem Hinweis erzeugen beide deutschen Grundvarianten für
keinen der 36 Namen ein gültiges Verb. Auch ein gültiges Verb
könnte höchstens 36/72 der verdeckten Belegungen lösen.
Eine leere Trefferliste belegt keine bewusste Enthaltung.

## Wo scheitern die Fortsetzungen?

| Messung am Ende | 1 Takt | 2 Takte |
|---|---:|---:|
| Vollständige Gruppen bei geübten Namen / 918 |636|711|
| Neue Gruppen, Silben vertauscht / 36 |16|24|
| Neue Gruppen, gleiche erste Silbe / 36 |22|1|
| Neue Gruppen, gleiche letzte Silbe / 36 |2|23|
| Übrige neue Gruppen / 288 |145|211|
| Erster Buchstabe richtig / 3168 |2892|2974|
| Ganze Gruppe mit richtigem ersten Buchstaben / 396 |214|259|
| Kein gültiges Zielverb / 3168 |154|0|
| Davon `hellt.` oder `beult.` |148|0|

Vor der ersten Antwort liegen zwei freie Takte bei einem Takt pro
Zeichen und ein freier Takt bei zwei Takten pro Zeichen. So bleiben
ab dem letzten Leerzeichen jeweils drei Takte. Für alle vorherigen
Zeichen und zwischen den Antwortzeichen verändert sich die Dauer.
Mit zwei Takten verschwindet der Schreibfehler in diesen drei Läufen.
Gleichzeitig verschiebt sich die Verwechslung auf eine andere
Silbenposition. Der Gesamtgewinn sagt wenig über einen konkreten Namen.

Die 185 vollständig gelösten Gruppen verteilen sich auf 85, 31 und
69 je Start, die 259 auf 113, 77 und 69. Die drei Starts wurden
bereits für andere Entwicklungsversuche verwendet. Für eine belastbare
Bestätigung braucht es unabhängige Starts.

## Direkt ausprobieren

Die Programme nutzen die trainierten Synapsen. Der Python-Aufruf
stellt die jeweilige Lernfolge her, prüft die Trennung neuer Namen,
erzeugt das Modell und vergleicht freie Antworten mit dem
[Messarchiv](dialog-words/german.json.gz). Danach genügt das
Rust-Programm mit der Modelldatei. Ein Leerzeichen am Ende der
Frage gehört zur Eingabe.

~~~sh
cargo build --release --locked --example neural_dialog --features checkpoint
programm=target/release/examples/neural_dialog
tools=docs/benchmarks/tools
ziel=$(mktemp -d)
python3 -B "$tools/dialog_word_demo.py" german "$ziel/eins" --train
"$programm" complete "$ziel/eins/model.nvt" 'Kolu ist ein Hund. Lira ist ein Wolf. Kolu ' 6 --response-wait 2
"$programm" complete "$ziel/eins/model.nvt" 'Kolu ist ein Wolf. Lira ist ein Hund. Kolu ' 6 --response-wait 2
"$programm" complete "$ziel/eins/model.nvt" 'Neli ist ein Hund. Luko ist ein Wolf. Neli ' 6 --response-wait 2
python3 -B "$tools/dialog_word_demo.py" two "$ziel/zwei" --train
"$programm" complete "$ziel/zwei/model.nvt" 'Neli ist ein Hund. Luko ist ein Wolf. Neli ' 6 --response-wait 1
~~~

Bei 16531 lauten die ersten beiden Antworten `bellt.` und `heult.`.
Der dritte Aufruf liefert fälschlich `heult.`. Mit zwei Takten stimmt
dieser Fall. Bei vertauschten Tieren schreibt das zweite Modell für
Neli wieder `bellt.` und liegt dabei falsch. Beide Modelle lösen
alle acht Fragen für Kolu und Lira. `--exact` beim Python-Aufruf
verlangt zusätzlich den gleichen Graphen bis auf Byte-Ebene. Ohne
`--train` prüft er das vorhandene Verzeichnis.

## Aufwand und Kontrolle

24 CPU-Läufe, bis zu vier parallel auf dem Ryzen 9 7900X. Pro Graph
117.504 Folgen zu 24 je Update und 705.024 Zielzeichen. 5.640.192
Übergänge bei vollen Sätzen, 4.935.168 mit Buchstabennamen, 3.995.136
mit Doppelpunkt, 2.585.088 mit dem Anfangsbuchstaben des Tiers,
1.880.064 mit beiden Kürzungen und 4.523.904 bei Einzelübung.
Bei einem Takt pro Zeichen kommen 235.008 freie Takte hinzu.
Bei zwei Takten verdoppelt sich die Zahl der Verarbeitungstakte je
Übergang, dazu kommen 117.504 freie Takte.

Die drei Grundläufe brauchen insgesamt 606,20 CPU-s für das Training
bei einem Takt oder 1.094,79 bei zwei. Über alle 24 Läufe
4.231,36 CPU-s Training, 499,44 Auswertung und 0,68 Export,
maximaler RSS pro Prozess 132.884 KiB.

~~~sh
tools=docs/benchmarks/tools
python3 -B "$tools/dialog_word_german.py" docs/benchmarks/dialog-words/german.json.gz
python3 -B -m unittest discover -s "$tools" -p test_dialog_word_worlds.py
ziel=$(mktemp -d)
python3 -B "$tools/dialog_word_german.py" "$ziel/german.gz" \
  --binary target/release/examples/neural_dialog --train "$ziel/train" --jobs 4
~~~
