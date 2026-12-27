# Die Reihenfolge beeinflusst das Binden von zwei Tieren an zwei Orte

Das Training in Ortsblöcken löst bei drei Initialisierungen auf zurückgehaltenen
Tierkombinationen **110 von 144 Fragepaaren**. Die durchgehend gemischte
Reihenfolge löst **49**. Beide erhalten dieselben Sätze und genauso viele
Updates. Die [vorab festgelegten Anforderungen](direct-binding-blocks-protocol.md)
an den Testwert sowie den Vorsprung gelten für alle drei Starts.
Die Ergebnisse betreffen eine kurze, feste Satzform mit zwölf Tierwörtern.

## Was wird gezählt?

Eine Szene benennt beide Tiere, etwa „Am Tor steht ein Hund. Am Bach steht
ein Hahn.“ Einmal beginnt die Frage mit „Vom Tor her“, einmal mit „Vom
Bach her“. Das Netz muss beide Geräusche und den zweiten Ort in der
richtigen Reihenfolge bis einschließlich des Endsymbols frei erzeugen.
Erst zwei vollständig korrekte Fortsetzungen ergeben einen Punkt.
Für eine Vierergruppe muss das auch mit vertauschter Satzreihenfolge
gelingen. Zwölf neue Tierpaare ergeben 96 Einzelprüfungen, 48
Fragepaare und 24 Vierergruppen. Keines dieser Paare kommt beim Lernen vor.

Bei fester Topologie trainieren 1.000 Zellen, 16.000 Synapsen,
109 direkte Ein- und ebenso viele Ausgänge in jedem Lauf an 3.628.800
Zielen. Jedes der 336 Beispiele kommt 432-mal vor. Die Vergleichsarme
unterscheiden sich nur in der Reihenfolge der beiden beschriebenen Orte
während der ersten 6.048 von 12.096 Updates. Pro Lauf beginnen exakt
72.576 Beschreibungen am Tor und ebenso viele am Bach. Ab der
Stabilisierung sind alle Beispiele und ihre Reihenfolge identisch.
Beim Lernen erhalten beide Zielverben das achtfache Gewicht.

## Auswahl mit Start 14701

| Reihenfolge | Bekannte Paare / 168 | Neue Einzelantworten / 96 | Neue Fragepaare / 48 | Vierergruppen / 24 | Verb-NLL | Neue Fragepaare ohne Schreiben |
|---|---:|---:|---:|---:|---:|---:|
| mixed | 14 | 46 | 4 | 0 | 0,419 | 1 |
| gate27 | 168 | 88 | **40** | 17 | 0,151 | 3 |
| gate54 | 168 | 84 | 37 | 16 | 0,245 | 6 |
| gate108 | 168 | 82 | 36 | 13 | 0,219 | 2 |
| brook27 | 168 | 81 | 34 | 14 | 0,288 | 8 |
| brook54 | 168 | 87 | 39 | 17 | 0,168 | 5 |
| brook108 | 168 | 80 | 33 | 13 | 0,224 | 9 |

Die sieben eingefrorenen Modelle reproduzierten alle 672 ursprünglich
ausgegebenen Fortsetzungen bei der Validierung wortgetreu. Ein Eingriff
von Beginn der Szene an senkt den Wert des Gewinners von 40 auf 3.
Der [direkte Tausch von Spuren](direct-binding-swap.md) grenzt den
Einfluss der beim Fragen noch vorhandenen Spuren weiter ein.

Bei der Prüfung längerer Texte zeigt sich eine deutliche Grenze. Bereits bei einem zusätzlichen Zwischensatz
mit sechs Tokens löst gate27 nur zwei von 168 Fragepaaren zu bekannten
Tieren. Der zweite Zwischensatz ergibt ebenfalls zwei. Alle sieben
Läufe haben bis dahin nur die kurze Form beim Training gesehen.
Wortschatz und zeitlicher Abstand ändern sich gemeinsam. Ein
[gemeinsames Training beider Längen](direct-binding-lengths.md)
prüft, wie weit sich diese Lücke schließen lässt.

Die sieben parallel ausgeführten CPU-Prozesse benötigten zusammen
18.396,54 s bei bis zu 23.952 KiB RSS je Prozess. Die erneute Auswertung
einschließlich der Schreibkontrolle dauerte insgesamt 25,38 s bei bis
zu 26.512 KiB. Der erste Abschnitt von gate54 stimmt nach 3.024 Updates
mit dem früheren [blocks-Verlauf](direct-binding-practice.md) überein.

[Einzelmessungen](direct-binding-blocks/results.tsv) ·
[Fortsetzungen](direct-binding-blocks/free.tsv) ·
[Prüfung der gespeicherten Graphen](direct-binding-blocks-replay)

~~~bash
python3 -B docs/benchmarks/tools/direct_order.py --interval --jobs 7
python3 -B docs/benchmarks/tools/direct_order.py --interval --report docs/benchmarks/direct-binding-blocks
python3 -B docs/benchmarks/tools/direct_frozen_binding.py --training docs/benchmarks/direct-binding-blocks --report docs/benchmarks/direct-binding-blocks-replay
~~~

## Wiederholungen und unabhängiger Test

Wir haben gate27 und mixed mit denselben zwei zusätzlichen
Initialisierungen wiederholt. Die 96 Antworten je Modell stimmen nach
dem Laden mit der Ausgabe am Trainingsende überein. Alle drei gate27-Modelle
erreichen mindestens 34/48 in der Validierung. Erst danach wurden die sechs
eingefrorenen Graphen auf den zwölf weiteren Tierkombinationen geprüft.
Die Auswertung kontrolliert die Trennung der 42 Trainings-, zwölf
Validierungs- und zwölf Testpaare sowie die Prüfsummen der Graphen.

| Start | Folge | Validierung / 48 | Test einzeln / 96 | Test paarweise / 48 | Beide Satzfolgen / 24 | Test paarweise ohne Schreiben / 48 |
|---|---|---:|---:|---:|---:|---:|
| 14701 | mixed | 4 | 37 | 3 | 0 | 1 |
| 14701 | gate27 | 40 | 86 | 38 | 17 | 5 |
| 14702 | mixed | 18 | 59 | 15 | 2 | 6 |
| 14702 | gate27 | 39 | 81 | 34 | 14 | 3 |
| 14703 | mixed | 31 | 76 | 31 | 10 | 5 |
| 14703 | gate27 | 40 | 86 | 38 | 15 | 8 |

Der Vorsprung beträgt 35, 19 und 7 von 48 Paaren, im Mittel 20,33.
Beim schwächsten Start erreicht gate27 die geforderten 34 Paare genau.
Die großen Schwankungen der gemischten Folge begrenzen die Übertragbarkeit
einer Aussage über die Größe des Effekts. Das Gewicht der Zielverben, die
Wortliste und die Satzschablone bleiben im Test unverändert.

**Wie zuverlässig ist eine einzelne Szene?** Die 144 Messungen wiederholen
dieselben 48 Szenen auf drei Graphen. Zählt man nachträglich nur Szenen,
die bei allen drei Initialisierungen beide Fragen bestehen, bleiben 22 von
48 bei gate27 und eine bei mixed. Bei vertauschter Satzreihenfolge lösen
alle drei gate27-Graphen sechs von 24 Zuordnungen konsistent. Nur bei einem
von zwölf Tierpaaren gelingen allen drei Graphen auch alle acht Varianten
einschließlich der umgekehrten Zuordnung beider Tiere. Die Auswahl der
Modelle erfolgte vor dieser Zusatzanalyse.

Ohne neue synaptische Spuren lösen die gate27-Graphen zusammen 16 von 144
Fragepaaren. Zum Vergleich der [Schreibzeitpunkte](direct-binding-windows.md)
und zum [zweiten Verb](direct-binding-second.md) verwenden wir ausschließlich
die Validierung.

Die vier weiteren Trainingsläufe benötigen zusammen 11.895,30 s bei
höchstens 31.208 KiB RSS je Prozess. Der anschließende Validierungsabgleich
dauert zusammen 21,97 s bei maximal 25.888 KiB. Der Test einschließlich
Schreibkontrolle über sechs Modelle dauert zusammen 35,26 s bei höchstens
32.380 KiB. Angegeben ist jeweils die Summe der Laufzeiten paralleler
CPU-Prozesse.

[Weitere Trainingsläufe 14702](direct-binding-blocks/14702) ·
[14703](direct-binding-blocks/14703) ·
[Testwerte](direct-binding-blocks-test/results.tsv) ·
[Alle Testausgaben](direct-binding-blocks-test/free.tsv)

~~~bash
python3 -B docs/benchmarks/tools/direct_assignment.py --report docs/benchmarks/direct-binding-blocks-test
~~~

Für eine Wiederholung des Trainings folgt auf die Auswahl oben je ein
Durchlauf für `SEED` 14702 und 14703. `RUN` steht für das jeweils
ausgegebene Verzeichnis mit Modellarchiven. `ARCHIVE` enthält die
Unterordner 14701, 14702 und 14703 mit den Dateien `gate27-interval.nvt`
und `mixed-interval.nvt`. Zur erneuten Auswertung neu trainierter Graphen
müssen die Optionen `--training` und `--replay` auf die entsprechenden
Verzeichnisbäume mit den neuen Prüfsummen verweisen.

~~~bash
python3 -B docs/benchmarks/tools/direct_order.py --interval --replicate docs/benchmarks/direct-binding-blocks --seed "$SEED" --jobs 2
python3 -B docs/benchmarks/tools/direct_frozen_binding.py --training "$RUN" --models "$RUN"
python3 -B docs/benchmarks/tools/direct_assignment.py --models "$ARCHIVE"
~~~

## Lokal ausprobieren

Das Programm verwendet die im gespeicherten Graphen enthaltene Wortliste.
Für das Beispiel mit Hund und Hahn aus der Validierung geben alle drei
gate27-Graphen nach „Vom Tor her“ die Folge „bellt es. Vom Bach her kräht
es.“ aus. „Vom Bach her“ führt zu „kräht es. Vom Tor her bellt es.“.
Nach dem Laden findet kein weiteres Training statt.

~~~bash
cargo build --release --locked --example neural_signal --features checkpoint
target/release/examples/neural_signal --complete "$ARCHIVE/14701/gate27-interval.nvt" "Am Tor steht ein Hund. Am Bach steht ein Hahn. Vom Tor her" 10
target/release/examples/neural_signal --complete "$ARCHIVE/14701/gate27-interval.nvt" "Am Tor steht ein Hund. Am Bach steht ein Hahn. Vom Bach her" 10
~~~
