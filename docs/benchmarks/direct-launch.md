# CUDA bei dünn besetzten Graphen

Im [Framework](https://github.com/SirGator/NERVA/commit/5f8ca96) lässt sich die Zahl der Threads für die Zellberechnung pro Block verändern. Bisher waren das 1.024 Threads. Bei 526 Zellen und vier parallelen Folgen sind es damit drei Blöcke, bei 128 Threads siebzehn Blöcke. Der Versuch belässt die Reihenfolge der Beiträge in jedem Neuron und die Kerne für einzelne Synapsen unverändert.

Der ungestoppte Prüfdurchgang vor der Messung vergleicht die Bitmuster der Zellzustände, Freigabezeitpunkte, letzten Synapsenspuren, aller beobachteten Ausgaben und Gradienten für Gewichte, lokale Verschiebung und Gedächtnis. Zusätzlich vergleicht er den getrennten Inferenzstrom über 88 Tokens ohne Rücksetzung. Die Ausgabe der Tabelle beginnt für jede Netzgröße erst nach vollständiger Übereinstimmung. Dann rotieren alle sechs Blockgrößen je einmal durch alle Startpositionen.

## Erste Messung während des Buchtrainings

Median auf einer RTX 3060 in ms pro Aufzeichnung samt Rückwärtsrechnung für vier Folgen mit je 22 Eingaben, vier internen Schritten und 135 beobachteten Neuronen. Enthalten sind Graphübertragung, Geräteallokationen und Gradientenrückgabe. Das Trainingsziel wird durch identische vorbereitete Gradienten an den Ausgängen ersetzt. Die Laufzeit eines kompletten Optimierungsschritts ist gesondert zu prüfen.

| Zellen | Kanten | 1.024 Threads | 128 Threads |
|---:|---:|---:|---:|
| 526 | 32.000 | 122,16 | 35,03 |
| 1.000 | 16.000 | 26,03 | 12,57 |
| 1.730 | 32.000 | 32,1 | 28,2 |
| 10.000 | 160.000 | 110,9 | 110,8 |

Die [Rohdaten](direct-launch-shared.tsv) enthalten auch 88 synchrone Beobachtungen eines laufenden Inferenzstroms. Der zweite Prozess teilt sich die Grafikkarte mit dieser Messung. Die Wartezeiten des Streams schwanken besonders stark. Deshalb ist ein zusätzlicher Durchlauf ohne andere Trainingsläufe vorgesehen. Die Werte für unterschiedliche Netzgrößen erlauben hier keinen isolierten Größenvergleich.

~~~bash
cargo run --release --example neural_signal --locked --features cuda,checkpoint -- --activity-launch 0 6 > /tmp/launch.tsv
python3 -B docs/benchmarks/tools/direct_launch.py /tmp/launch.tsv
~~~

## Beiträge mehrerer Synapsen gleichzeitig berechnen

[Gruppen innerhalb eines Warps](https://github.com/SirGator/NERVA/commit/8ba1246) verarbeiten die Kanten eines Neurons zusammen. Je größer die Gruppe, desto mehr gleichzeitige Speicherzugriffe, aber auch zusätzliche Übertragungen innerhalb der Gruppe. Die feste Reihenfolge der Addition bleibt erhalten. Der Prüfdurchgang umfasst je Wahl der Gruppengröße 557.220 bis 7.923.760 32-Bit-Werte pro Graph. Bei allen vier Größen stimmen sämtliche geprüften Bits mit der seriellen Summation auf demselben Gerät überein.

Zwei weitere Reihen mit sieben rotierenden Einstellungen wurden während desselben laufenden Buchversuchs gemessen. Die erste Version wählte die Breite [dynamisch](direct-gather-dynamic.tsv) in der Schleife. Die zweite [spezialisiert](direct-gather-specialized.tsv) die Breiten 1, 8 und 16 bereits beim Kompilieren. Unterschiedliche Fremdlast macht einen direkten Vergleich der beiden Reihen unsicher. Hier stehen die synchronisierten Batchmediane der zweiten Reihe in ms.

| Zellen | 1.024 Threads, einzeln | 128 Threads, einzeln | 128 Threads, Gruppen zu 8 | 128 Threads, Gruppen zu 16 |
|---:|---:|---:|---:|---:|
| 526 | 125,47 | 54,91 | 33,05 | 15,74 |
| 1.000 | 32,17 | 24,52 | 8,02 | 14,57 |
| 1.730 | 61,96 | 67,22 | 20,89 | 32,56 |
| 10.000 | 212,93 | 207,99 | 96,85 | 104,84 |

Die Kandidaten für die nächste Prüfung sind 128 Threads mit 16 pro Neuron bei 526 Zellen und acht pro Neuron bei den drei anderen Größen. Vor der Übernahme in die Voreinstellung prüfen wir auch den vollständigen Trainingslauf und wiederholen die Messung ohne konkurrierendes Training. Für den gemessenen Teil muss die Reihenfolge der Gradienten gleich bleiben.

~~~bash
cargo run --release --example neural_signal --locked --features cuda,checkpoint -- --activity-launch --gather 0 7 > /tmp/gather.tsv
python3 -B docs/benchmarks/tools/direct_launch.py /tmp/gather.tsv
~~~

## 4.096 vollständige Trainingsupdates

Zum ersten Abgleich dient `single` mit Start 14801 aus dem [Buchversuch](direct-library-protocol.md). Bei 128 Threads pro Block und 16 pro Neuron sind alle zwölf Messungen für Verlust und Treffer identisch. Das eingefrorene Modell einschließlich Tokenizer hat 1.984.625 Bytes. Der direkte Dateivergleich zum ursprünglichen Training ergab Übereinstimmung für jedes Byte.

| Lauf | Training in s | Gesamt in s | Spitzen-RSS in KiB | Beobachtetes GPU-Maximum in MiB |
|---|---:|---:|---:|---:|
| Ursprünglicher Code | 304,32 | 361,60 | 290.268 | 138 |
| Gruppe mit 16 Threads | 150,46 | 208,96 | 286.768 | 138 |

Die [Messungen](direct-gather-pilot.tsv) umfassen je 360.448 Ziele. Nur beim neuen Lauf war das laufende Buchtraining gleichzeitig auf der GPU. Die Messung dient primär der Funktionskontrolle. Die Zeiten sind keine Schätzung eines festen Beschleunigungsfaktors. Beide Auswertungen laufen auf der CPU. Mit dem ursprünglichen Binärprogramm aus dem Start des Buchversuchs und dem neuen Programm aus diesem Stand lassen sich die Dateien wie folgt vergleichen.

~~~bash
d=$(mktemp -d)
books=../../Messungen/token-text/gutenberg-expanded
old=../../Messungen/NERVA-Token-Library-14801
cargo build --release --example neural_signal --locked --features cuda,checkpoint
target/release/examples/neural_signal --library --cuda-layout 0 128 16 14801 526 2 loop single validation "$books" "$d/new.nvt" > "$d/new.tsv"
cmp "$old/single-14801.nvt" "$d/new.nvt"
diff <(cut -f1-14 "$old/single-14801.tsv") <(cut -f1-14 "$d/new.tsv")
~~~
