# Welche Kombinationen muss das Netz kennenlernen?

Namen, Kategorien und Antwortzeichen können an jeder Position
bekannt sein, während ihr Zusammenspiel ungeübt bleibt. In drei
Entwicklungsstarts erreichen wir dann **0/396 vollständige Gruppen**.
Mit denselben Einzelhäufigkeiten und gemeinsam geübten Kategorien
sind es **380/396**. Alle Testnamen fehlen jeweils im Training.

## Welche Erfahrung wurde verändert?

Wir verwenden die [zwei Lernwelten](dialog-words-worlds.md). X und Y
bedeuten immer `1.` und `2.`. Die Bedeutung von M und N hängt von
der Lernerfahrung ab. In Welt 12 gilt M → `1.` und N → `2.`,
in Welt 21 genau umgekehrt. Bei der identischen Anfrage `ABM|CDN?CD`
lautet die richtige Antwort also einmal `2.` und einmal `1.`.
Der Graph erfährt die Welt ausschließlich über die Zielzeichen.

| Kürzel | Kategorie beim ersten Namen | Beim zweiten | Beispiel |
|---|---|---|---|
| K | X oder Y | X oder Y | `ABX\|CDY?AB` |
| L | M oder N | X oder Y | `ABM\|CDY?AB` |
| R | X oder Y | M oder N | `ABX\|CDN?AB` |
| T | M oder N | M oder N | `ABM\|CDN?AB` |

Die ersten 2.448 Updates enthalten ausschließlich K mit verschiedenen
Kategorien. Alle Varianten eines Starts haben bis dahin vier identische
exportierte Graphen. Ab Update 2.449 üben sie alle vier Belegungen der
jeweils gewählten Familien, immer mit beiden Fragen. Beim Wechsel
zwischen zwei Familien wechseln vollständige Batches ab. Die letzten
beiden Varianten durchlaufen zuerst 1.224 Updates mit einer Familie,
dann 1.224 mit der anderen.

**Kontrollvergleich L/R gegen K/T.** Pro geordnetem Trainingsnamenpaar,
gefragtem Namen und Position ist die Häufigkeit jeder Kategorie identisch.
Auch die Anzahl und Reihenfolge der Namenspaare bleibt gleich. Nur welche
Kategorien am ersten und zweiten Namen gemeinsam vorkommen, unterscheidet
sich systematisch. Die Kopplung verändert auch die Reihenfolge der
Kategorien innerhalb der Lernfolge. L/R enthält keine Übung mit zwei M/N
und nach der Hälfte keine Übung mit zwei X/Y.

## Übertragung auf zwei neue Namen

Jede Spalte umfasst 132 geordnete neue Namenspaare pro Start.
Vollständig bedeutet alle acht Fortsetzungen samt Punkt in **beiden**
Lernwelten, also 16/16. K hat in beiden Welten dieselben Zielzeichen.
Bei T wechseln alle Zielzeichen. L und R enthalten beide Fälle.

| Übung in der zweiten Hälfte | K / 396 | L / 396 | R / 396 | T / 396 |
|---|---:|---:|---:|---:|
| Nur K |383|0|0|0|
| Nur L |0|384|0|0|
| Nur R |0|0|382|0|
| L/R abwechselnd |0|370|376|0|
| K/T abwechselnd |381|246|149|380|
| Nur T |0|0|0|382|
| L dann R |0|0|384|0|
| R dann L |0|384|0|0|

Die Übertragung ist asymmetrisch. K/T reicht für einen Teil der
gemischten Fälle aus. L/R löst die beiden geübten Familien, verliert
aber K und erreicht keine vollständige T-Gruppe. Bei L dann R sind
nach 3.672 Updates noch 382 L-Gruppen richtig, bei R dann L sind es
382 R-Gruppen. Am Ende sind es für die jeweilige erste Familie null.
Bei alternierender Übung bleiben beide weitgehend erhalten.
Die [erneute Messung mit denselben zwölf Graphen](recovery-reference.md)
verfolgt, welche einzelnen Antworten und Gruppen erhalten bleiben.

## Wie viel gelingt innerhalb einer T-Gruppe?

| Übung | Fragen in beiden Welten / 3168 | Gleiche Eigenschaft / 1584 | Konflikt, erster Name / 792 | Konflikt, zweiter Name / 792 |
|---|---:|---:|---:|---:|
| Nur K |0|0|0|0|
| Nur L |1363|1110|253|0|
| Nur R |68|68|0|0|
| L/R abwechselnd |2177|1448|703|26|
| K/T abwechselnd |3114|1584|766|764|
| Nur T |3134|1584|781|769|
| L dann R |600|600|0|0|
| R dann L |1255|1241|14|0|

Das Scheitern bei L/R konzentriert sich auf die Frage nach dem
zweiten Namen im Konflikt. Bei neuen Paarungen sind 703 gegenüber
26 Antworten in beiden Welten korrekt. Bei bereits geübten Namen
entsteht ebenfalls keine vollständige T-Gruppe (0/918, gegenüber
891/918 bei K/T). Das grenzt die Lücke auf die Kategorieverknüpfung
und die Position der Frage ein. Eine Ursache im Zellmechanismus
lässt sich daraus nicht herleiten. Die drei Starts sind explorativ,
die vielen Fragen pro Graph sind abhängig.

## Reproduktion

[Archiv mit den erzeugten Antworten und Laufdaten](dialog-words/category-pairs.json.gz).
48 CPU-Läufe auf dem Ryzen 9 7900X, bis zu drei parallel. Je Graph
15 Eingangs-, 32 innere und 15 Ausgangsneuronen, 1.149 Synapsen.
4.896 Updates zu 24 Folgen, 117.504 Folgen, 235.008 Zielzeichen,
1.292.544 Übergänge und 235.008 freie Takte. Insgesamt 1.372,91 CPU-s
Training, 637,85 CPU-s Auswertung und 0,91 CPU-s Export.
Maximaler RSS pro Prozess 73.048 KiB. Der Prüfer rekonstruiert
die Lernfolge, kontrolliert die Häufigkeiten und wertet die freien
Fortsetzungen beider Welten erneut aus.

~~~sh
tools=docs/benchmarks/tools
python3 -B "$tools/dialog_word_category_pairs.py" docs/benchmarks/dialog-words/category-pairs.json.gz
python3 -B -m unittest discover -s "$tools" -p test_dialog_word_worlds.py
cargo build --release --locked --example neural_dialog --features checkpoint
root=$(mktemp -d)
python3 -B "$tools/dialog_word_category_pairs.py" "$root/pairs.gz" \
  --binary target/release/examples/neural_dialog --train "$root/run" --jobs 3
~~~

Im [nächsten Vergleich](dialog-words-bridge.md) kehrt K während der
Übung von L und R zurück. Wir messen die Übertragung auf T und den
Anteil der Fehler, der erst bei beiden Änderungen gemeinsam auftritt.
