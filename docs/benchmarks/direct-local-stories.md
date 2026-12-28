# Fortlaufendes Lernen mit 21 direkten Wortports

**9.645 von 10.240 Sätzen** gelingen nach der Ausbildung über
24 aufeinanderfolgende Sätze. Mit Neustart vor jedem Satz sind es
1.305. Die Aufgabe bleibt eine kleine künstliche Grammatik.
Das Netz sieht pro Tier drei Modalverben und soll auch mit dem
vierten das passende Verb und den Punkt erzeugen.

[Protokoll](direct-local-stories-protocol.md). 20 neue Grundgraphen,
zwei Verbzuordnungen und je 256 fortlaufende, gemischte Aufgaben. Bei
freier Fortsetzung muss das Netz das Modalverb zusätzlich selbst
wählen. Die Wortfolge fließt auch nach Fehlern weiter in den Graphen.
Die beiden Aufgabentypen sind im selben Strom verschachtelt. Das kann
die Erholung von einem Fehler begünstigen.

| Ausbildung | Ab Tier / 5.120 | Ungesehene Paarung / 5.120 | Gesamt / 10.240 | Alle Fälle auf beiden Zuordnungen / 20 |
|---|---:|---:|---:|---:|
| Frühere Tierregel mit Neustarts | 22 | 1.283 | 1.305 | 0 |
| Gemischt, Neustart pro Satz | 22 | 1.283 | 1.305 | 0 |
| Je vier Sätze | 2.277 | 4.002 | 6.279 | 0 |
| Je 24 Sätze | 4.673 | 4.972 | 9.645 | 0 |
| Je 24, frühere Schreibregel beim Lernen | 4.867 | 5.073 | 9.940 | 2 |

Der primäre Vergleich zwischen 24 Sätzen und einem gewinnt 8.340
Antworten auf allen 20 Graphen. Unter 10.000 gepaarten Ziehungen
ganzer Grundgraphen liegt das deskriptive 95-%-Perzentilintervall bei
75,18 bis 87,32 Prozentpunkten. In den vier Vierteln der Sitzungen
gelingen 2.365, 2.435, 2.440 und 2.405 Sätze von je 2.560.
Die geforderten 95 % erreicht das Modell bei neuen Kombinationen
mit 97,11 %, ab Tier allein fehlen bei 91,27 % noch 191 Antworten.

Die frühere Schreibregel mit Stärke 0,65 während des Lernens und
`signed` wie in allen anderen Armen im Betrieb erreicht 95,06 %
und 99,08 %. Bei freier Wahl liegt sie **drei Sätze** über der
Schwelle. Die Wirkung muss separat bestätigt werden. Auf 16076
entfallen allein 122 der 295 gewonnenen Sätze.

## Gewachsene Hemmung und Fehler

| Eingriff an der Variante mit 24 Sätzen und signed | Vollständige Sätze |
|---|---:|
| Unverändert | 9.645 |
| Keine neuen Kurzzeitspuren im Betrieb | 9.649 |
| Gewachsene erregende Kontakte gesperrt | 80 |
| Gewachsene hemmende Kontakte gesperrt | 816 |
| Viermal hemmende Quellen vertauscht | 4.939, 4.461, 5.494, 4.845 |

Sowohl die erregenden als auch die hemmenden Kontakte tragen hier zur
Funktion bei. Gegen den Mittelwert der vier Vertauschungen gewinnt
die lokale Quellwahl 4.710,25 Folgen auf allen 20 Grundgraphen.
Der Test belegt keinen Vorteil für das Schreiben schneller Spuren im
Betrieb. Es gibt im unveränderten Arm 406 Fehler am Modalverb und
189 zu frühe Punkte an der Verbstelle. Wenn die Ausgabe bis zum
Verb stimmt, folgt in jedem Fall der Punkt. Es gab keine Gleichstände.

## Kontrolle ab Ruhe

Beim ersten Grundgraphen mit der stärkeren Schreibregel aus der
letzten Tabellenzeile zeigt die direkte Wortdemo eine weitere Grenze.
Nach den acht nacheinander einzeln vorgegebenen Tiernamen kommt
**fünfmal zuerst ein Punkt**. Erst ab „Wölfe“ stimmen alle drei
Folgewörter. Die acht zurückgehaltenen Tier-Modal-Paare in einer
eigenen neuen Sitzung gelingen dagegen sämtlich. Eine gemischte
Prüfung kann eine Schwäche beim Start oder bei rein freier
Fortsetzung verdecken. Das Beispiel wurde nach der Hauptmessung
untersucht und ist kein unabhängiger Test.

~~~sh
cargo build --locked --release --example neural_signal --features checkpoint
python3 -B docs/benchmarks/tools/direct_local_stories.py
python3 -B docs/benchmarks/tools/direct_local_stories.py --collect /tmp/new-stories --jobs 6
ex=target/release/examples/neural_signal
"$ex" --local-pairing transfer stories 16072 0 old save /tmp/animals.nvt
printf 'Hunde\nKatzen\nPferde\nSchafe\nKühe\nWölfe\nFrösche\nMäuse\n' |
  "$ex" --stream-words /tmp/animals.nvt signed 3
printf 'Hunde können\nKatzen sollen\nPferde wollen\nSchafe dürfen\nKühe können\nWölfe sollen\nFrösche wollen\nMäuse dürfen\n' |
  "$ex" --stream-words /tmp/animals.nvt signed 2
~~~

[Prozessdaten, Kontaktlisten und alle Wortfolgen](direct-local-stories).
200 Prozesse mit 545,639 CPU-Sekunden, höchstens 21.172 KiB RSS pro
Prozess. Der separat exportierte Beispielgraph belegt 273.841 Bytes.
In den Messdaten steht ein Zeichen zur Basis 36 pro Wort, 21 steht für
einen Gleichstand. Die Prüfung rekonstruiert Reihenfolge, Eingaben,
Tickzahl, Antworten und Vorzeichen direkt aus den protokollierten
Ereignissen. Pro Modell wurden 24.576 Wörter verarbeitet, davon 96
unterschiedliche Wortpositionen in 24 Sätzen, über 256 Wiederholungen.
