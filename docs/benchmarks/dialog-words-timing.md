# Welche Fähigkeit braucht zusätzliche Zeit?

Bei der [Kopierregel](dialog-words-speed.md) halfen kürzere Reize.
Beim Wählen zwischen zwei Buchstaben kommt es dagegen darauf an,
wie lange der letzte, entscheidende Reiz vor der ersten Antwort
wirken kann. Bei zwei Takten pro Zeichen und sofortiger Ausgabe
ändert sich der erste Buchstabe in **keinem von 72 Vergleichen**,
wenn wir zwischen 1 und 2 umschalten. Ein freier Takt vor der
Antwort ermöglicht diesen Wechsel. Wie oft er gelingt, hängt
auch von der Dichte der Verbindungen und der Übung ab.

## Reizdauer und Zeitpunkt der Ausgabe

Die [fünf Aufgaben](dialog-words.md) werden mit denselben Beispielen
in 1.530 Updates geübt. Wir mischen sie in jeder Gruppe von fünf
Batches. Die Gegenproben eines Falls bleiben zusammen. Sechs
Startgraphen 16530 bis 16535, je 11 Ein- und Ausgabeneuronen,
im Regelfall 16 innere Zellen und 12 Eingangskontakte je Zeichen.
Die letzte Spalte verlangt für zwei neue Namen beide Antworten
in beiden Reihenfolgen. Alle Treffer verlangen auch den Punkt.
Die Pause wirkt einmal vor der ersten Ausgabe. Dabei läuft die
Dynamik ohne vorgegebenes Zeichen weiter.

| Takte pro Reiz + Pause | Kopie / 72 | Gleicher Anfang trotz anderer Stelle / 72 | Beide Stellen richtig / 72 | Ganze Namenswahl / 396 |
|---|---:|---:|---:|---:|
|2 + 0|43|72|0|0|
|2 + 1|39|56|15|0|
|2 + 2|34|42|30|0|
|3 + 0|32|66|6|0|
|4 + 0|30|57|15|0|
|2 + 1, 32 innere Zellen, 24 Kontakte|69|20|52|0|
|2 + 1, Entwicklung ab 16 Zellen|46|52|20|0|

Die erste Zeile folgt aus der [zeitlichen Erreichbarkeit](dialog-roles-timing.md).
Ob ein Wechsel zur richtigen Entscheidung führt, wird gesondert
gemessen. Die 32-Zellen-Variante ändert sowohl Größe als auch
Kontaktzahl. Von den 1.584 einzelnen Entscheidungen zwischen zwei
neuen Namen trifft sie 406, doch nur bei 13 von 792 Reihenfolgen
stimmen beide Ausgaben. Die übrigen sieben Bedingungen im
[Archiv](dialog-words/duration.json.gz) variieren die Datenfolge.
Bei fünf aufeinanderfolgenden Aufgabenblöcken bleiben am Ende
weder mit noch ohne Pause vollständige Einzelzeichen erhalten
(je 0/36). Bei fünf durchmischten Batches sind es jeweils 36/36.

## Mehr Übung im selben Netz

Drei Entwicklungsgraphen 16530 bis 16532, vier Durchgänge über
dieselbe Folge, zusammen 6.120 Updates, 146.880 Beispiele, 910.656
Übergänge und 352.512 Lernziele je Lauf. Die strukturelle Variante
startet mit demselben Graphen wie die dritte Zeile. Am Ende hat sie
32 zusätzliche Zellen, 64 Relaiskanten, 406 bis 408 weitere
Verbindungen und 95 bis 96 entfernte Kanten. Für die anderen
Varianten bleibt die Topologie fest. Die Gewichte werden in jeder
Variante gelernt. Die folgenden Werte zählen vollständig bestandene
Gruppen neuer Namen am letzten Stand.

| Innere Zellen, Pause | Kanten am Ende | Kopie beider Richtungen / 18 | Beide Positionen in beiden Richtungen / 18 | Namenswahl / 198 | Zuordnung / 396 |
|---|---:|---:|---:|---:|---:|
|16, 1|382|15|9|0|3|
|32, 0|945|8|0|0|1|
|32, 1|945|14|10|0|8|
|32, 2|945|12|15|0|4|
|32 auf 64, 1|1319–1322|12|13|1|34|
|48, 1|1711|15|8|0|3|

**Auswahl eines Namens.** Bei `AB|CD1` wird `AB.` erwartet, bei
`AB|CD2` die Folge `CD.`. Die Entwicklungsvariante steigert bei
geübten Namen die Zahl vollständiger Gruppen von 0 über 2 und 47
auf 72 von 459. Bei neuen Namen sind es 0, 2, 2 und 1 von 198.
Die 264/792 richtigen Einzelentscheidungen am Ende rechtfertigen
keinen Schluss auf eine stabile Auswahlregel.

**Zuordnung einer Eigenschaft.** Für jedes geordnete Paar prüfen wir
alle vier möglichen Belegungen beider Namen mit 1 und 2 und fragen
in beiden Richtungen ab. Bei unterschiedlichen Werten treffen die
Graphen mit Entwicklung 447/792 Fragen nach dem ersten und 505/792
nach dem zweiten Namen. Bei gleichen Werten stimmen alle 1.584.
Insgesamt ergeben sich 2.536/3.168 Treffer, 167 Gruppen mit mindestens
sieben und 34 mit acht Treffern. Bei fester Struktur mit 32
inneren Zellen und einem freien Takt sind es 2.442 Treffer, 101
Gruppen mit mindestens sieben und acht mit allen acht. Bei den
drei einzelnen Startgraphen sind es 13, 14 und 7 perfekte Gruppen
mit Entwicklung gegenüber 5, 2 und 1 ohne. Ein Modell, das stets
die letzte Eigenschaft verwendet, löst schon 2.376 Einzelaufgaben.
Das erklärt die Lücke zur strengen Gruppenmetrik.

Die Graphen wurden für die Entwicklung mehrfach verwendet. Der
Vergleich mit Strukturentwicklung verändert mehrere Prozesse und das
endgültige Rechenbudget gemeinsam. Er isoliert keine einzelne
Lernregel. Die [Lernstände](dialog-words/longer.json.gz) zeigen
außerdem Rückgänge. Beim dritten plastischen Graphen sinkt die
Zahl perfekter neuer Zuordnungen von 13 im ersten Durchlauf auf
sieben am Ende.

## Ressourcen und Wiederholung

| Umfang | Training CPU-s | Freie Auswertung CPU-s | Export CPU-s | Höchster RSS in KiB |
|---|---:|---:|---:|---:|
|84 kurze Läufe|353,80|35,34|direkt|49280|
|18 lange Läufe und 72 Zwischenstände|583,42|57,45|0,15|61860|

Bis zu fünf gleichzeitige Prozesse auf dem Ryzen 9 7900X. Die
CPU-Zeiten sind Summen, der RSS das Maximum eines Prozesses.

~~~sh
tools=docs/benchmarks/tools
data=docs/benchmarks/dialog-words
python3 -B "$tools/dialog_word_timing.py" "$data/duration.json.gz"
python3 -B "$tools/dialog_word_training.py" "$data/longer.json.gz"
cargo build --release --locked --example neural_dialog --features checkpoint
bin=target/release/examples/neural_dialog
root=$(mktemp -d)
for name in timing training
do
  python3 -B "$tools/dialog_word_$name.py" "$root/$name.gz" --train "$root/$name" --binary "$bin"
done
~~~
