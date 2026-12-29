# Können zwei neue Namen gleichzeitig eine Eigenschaft tragen?

Bei zwei im Training unbekannten Namen löst der Graph **324 von
396 Achtergruppen**, wenn er zuvor an anderen Namen verschiedene
Eigenschaften unterscheiden musste. Bei denselben gemischten
Batches sind es 155. Der wichtigste Fehler liegt bei Namen, die
aus denselben zwei Zeichen in anderer Reihenfolge bestehen. In
dieser Teilmenge gelingt mit der Vorübung **keine von 36 Gruppen**.

## Aufgaben und Kontrollen

* Für `EA1|DF2?EA` ist die Zielantwort `1.`. Die beiden Zahlen
  wechseln unabhängig, beide Namen werden abgefragt. Für dieselbe
  Schreibweise kann jede Eigenschaft richtig sein.
* Bei der **Position** stehen dieselben Zeichen am Eingang. Hier
  soll das Netz nur angeben, an welcher Stelle der Name steht.
* Bei der **Wertauswahl nach Position** ersetzt die Positionsnummer
  die letzte Zweierfolge. Die Eigenschaften müssen noch voneinander
  unterschieden werden. Ein Vergleich der Namen ist entbehrlich.

Die Eingabe enthält nur die sichtbaren Zeichen. Der Graph erhält
weder eine Tabelle noch eine Rolle oder ein Signal zur Aufgabenart.
Die drei Aufgabentypen werden separat trainiert. Für die Kombination
bekannter Buchstaben zu Namen verwenden wir wieder die drei
Entwicklungsgraphen 16530 bis 16532. Für jeden Graphen bestehen die
18 Übungsnamen und zwölf neuen Namen aus den sechs Buchstaben A
bis F. Jedem Paar von Buchstaben ordnen wir beide Leserichtungen
demselben Teil zu. **Keiner der beiden Prüfnamen** wurde als
Beispielname geübt. Die Buchstaben selbst sind alle bekannt.

Alle geordneten Paare unterschiedlicher Namen werden geprüft. Die
Achtergruppe verlangt sämtliche vier Belegungen, beide Fragen und
den Punkt. Pro Graph entstehen 306 Übungsgruppen und 132 neue
Gruppen. Jedes der zwei Ausgabezeichen entsteht aus der Aktivität
aller elf konkurrierenden Ausgangszellen. Die eigene erste Wahl
wird wieder eingespeist. Wir prüfen genau zwei Ausgaben.

## Welche Kombinationen gelingen?

| Übung oder Aufgabe | Geübt / 918 | Neue Antworten / 3168 | Neu vollständig / 396 | Gleicher Anfang / 36 | Gleiches Ende / 36 | Umkehrung / 36 | Übrige / 288 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Erst verschiedene Eigenschaften |755|3038|324|33|34|0|257|
| Dieselben Batches gemischt |450|2681|155|9|6|2|138|
| Durchweg alle Belegungen |348|2750|158|5|2|2|149|
| Position |864|2992|360|36|36|0|288|
| Wertauswahl nach Position |918|3168|396|36|36|36|288|

Die Vorübung umfasst 1.224 Updates mit verschiedenen Eigenschaften
und anschließend 1.224 mit allen Belegungen. Die drei einzelnen
Graphen lösen 111, 100 und 113 der jeweils 132 neuen Gruppen.
Zum Vergleich sind es bei gemischten Batches 95, 22 und 38.
Diese Entwicklungsergebnisse wurden mehrfach betrachtet und
dienen der Auswahl weiterer Versuche.

Die Positionsaufgabe löst alle 360 neuen Gruppen ohne Umkehrungen.
Bei Umkehrungen lösen die Graphen selbst von den **54 geübten**
Gruppen keine. Eine Repräsentation, die nur erfasst, welche
Buchstaben vorkommen, wäre mit diesem Muster vereinbar. Der Test
unterscheidet noch nicht, ob die Reihenfolge innerhalb der
Zellzustände verloren geht oder bei der Ausgabe ungenutzt bleibt.

Das Weglassen des Trennzeichens `|` ergibt 250 statt 324
vollständige neue Gruppen, das Weglassen des Fragezeichens 303,
das Weglassen beider 298. Auch hier bleiben die Umkehrungen bei
null. Bei einer ersten Phase mit Positionsfragen entstehen 188
vollständige Gruppen, bei einer ersten Phase mit Auswahl nach
Position 46. Die kürzeren Formate verändern die Zahl der Takte.

## Was ändert gezielte Übung von Umkehrungen?

Wir ersetzen die ersten 612 der 2.448 Updates durch reine
Umkehrungsübungen mit verschiedenen Eigenschaften. Es folgen 612 Updates mit verschiedenen Eigenschaften
auf allen Paaren und 1.224 über alle Belegungen. Die ersten vier
Zeilen der Tabelle verwenden dieselben Batches, in unterschiedlicher
Reihenfolge. Alle Umkehrungsfälle der Prüfung bleiben unbekannt.

| Anordnung | Geübte Umkehrungen / 54 | Neue Umkehrungen / 36 | Neue Gruppen insgesamt / 396 |
|---|---:|---:|---:|
| Umkehrungen zuerst |10|4|228|
| Erste Hälfte gemischt |1|1|94|
| Alle Batches gemischt |32|12|177|
| Umkehrungen im zweiten Viertel |17|8|114|
| Umkehrungen in der ganzen ersten Hälfte |51|6|32|
| Nur die Position, zwei Viertel mit Umkehrungen |54|25|209|

Bei der ersten Zeile gelingen nach dem ersten Viertel zehn neue
Umkehrungsgruppen, dann eine, eine und vier am Ende. Beim reinen
Positionsversuch verbessert die hohe Übungshäufigkeit die
Unterscheidung der Reihenfolge, während viele andere Paare
verloren gehen. Das ist ein beobachteter Zielkonflikt für die
getesteten Abläufe. In keiner Variante wird ein Programm zur
Zuordnung oder zum Umdrehen eines Namens bei der Ausgabe verwendet.

Die [Messung der Zustandsabstände](dialog-words-separation.md) prüft,
welche Unterschiede vor und nach derselben Frage noch messbar sind.

## Aufwand und Nachprüfung

Je 36 Trainingsprozesse mit 58.752 Folgen und 117.504 Entscheidungen
pro Prozess. Das Standardformat braucht 646.272 Übergänge und
1.351.296 neuronale Schritte pro Lauf. Je entferntem Reiz sinkt
die Zahl der Übergänge um 58.752, sofern alle Beispiele betroffen
sind. Standardmäßig 54 Zellen, 945 Verbindungen und zwei Takte mit
einer zusätzlichen freien Zeiteinheit vor der Antwort. Die
Entwicklungsvariante der zweiten Serie endet bei 85 Zellen und
1.289 bis 1.304 Verbindungen. Höchstens fünf gleichzeitige
CPU-Prozesse auf dem Ryzen 9 7900X.

| Archiv | Training CPU-s | Auswertung CPU-s | Export CPU-s | Höchster RSS KiB |
|---|---:|---:|---:|---:|
|[Neue Namen](dialog-words/names.json.gz)|651,50|75,95|0,27|52012|
|[Umkehrungen](dialog-words/reversals.json.gz)|739,67|85,91|0,28|55280|

~~~sh
tools=docs/benchmarks/tools
d=docs/benchmarks/dialog-words
python3 -B "$tools/dialog_word_names.py" "$d/names.json.gz"
python3 -B "$tools/dialog_word_reversal.py" "$d/reversals.json.gz"
python3 -B -m unittest discover -s "$tools" -p 'test_dialog_word_reversal.py'
cargo build --release --locked --example neural_dialog --features checkpoint
bin=target/release/examples/neural_dialog
root=$(mktemp -d)
for name in names reversal
do
  python3 -B "$tools/dialog_word_$name.py" "$root/$name.gz" --train "$root/$name" --binary "$bin"
done
~~~
