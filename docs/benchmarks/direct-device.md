# GPU-Training und laufende Ausgabe bis zu einer Million Neuronen

Ein Graph mit einer Million Zellen, vier Millionen Synapsen und je
32.768 festen Ein- und Ausgabezellen erreichte auf einer RTX 3060
**39,0 frei erzeugte Tokens pro Sekunde**. Die vorbereitete Sitzung
belegte 136.131.140 Byte in Gerätearrays. Der Gesamtprozess benötigte
bis zu 7,46 GiB Hauptspeicher. Die GPU übernimmt die neuronalen
Übergänge, Freigaben, Spuren und die Rückwärtsrechnung. Der Host
übernimmt die Lernzielfunktion, die Optimierung, den Graphenaufbau und
die Auswahl des Folgetokens.

Das sind technische Kurzläufe. Bei einer Million Neuronen kam das Modell
nach drei Updates in 1.024 Ausgaben auf **vier verschiedene Tokens**.
Die NLL der wiederholten Trainingsfolge blieb nahe dem Wert einer
Gleichverteilung von ln(32.768) ≈ 10,3972. Diese Messung prüft keine
Sprachfähigkeit. Die Vollausbildung eines Millionennetzes bleibt offen.

## Versuchsaufbau

Wir bauen den unveränderten direkten Startgraphen aus [H101](h101.md)
mit den normalen Modellparametern und Startwert 13501 auf. Die Folge
beginnt mit Token 0 und dem letzten Port. Der Rest stammt aus SplitMix64
mit Startwert 14501. Jeder Lauf trainiert dieselbe Folge von 22
Übergängen einmal pro Lernratenphase, also insgesamt 66 Ziele bei
fester Topologie. Jede Eingabe beansprucht vier physische Schritte.

Wir lesen mit identischen Gewichten zunächst alle Logits eines
22-Token-Prompts auf der CPU und der GPU. Dann führen wir in derselben
GPU-Sitzung 1.024-mal das Token mit der höchsten Aktivität zurück.
Der letzte Messpunkt schließt die Übertragung der letzten
Ausgabeaktivität ein. Ein Neustart ohne erneute Graphübertragung muss
den Prompt auch ohne Zwischenablesungen exakt reproduzieren.
Nur der explizite Diagnosevergleich speichert kurzzeitig alle 22
Logitvektoren auf dem Host.

| Neuronen | Synapsen | Vokabular | Training in Zielen/s | Prompt CPU in Tokens/s | Prompt GPU in Tokens/s | Frei GPU in Tokens/s | Verschiedene Tokens |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.000 | 16.000 | 135 | 1.108,85 | 2.700,75 | 4.834,17 | 5.335,35 | 4 |
| 100.000 | 400.000 | 32.768 | 69,75 | 58,89 | 804,24 | 902,68 | 171 |
| 1.000.000 | 4.000.000 | 32.768 | 5,35 | 5,29 | 36,63 | 39,03 | 4 |

| Neuronen | GPU-Arrays im Betrieb in Byte | Max. RSS in KiB | Beobachtetes GPU-Maximum in MiB | Max. Logitabweichung beim Prompt |
|---:|---:|---:|---:|---:|
| 1.000 | 424.608 | 284.676 | 138 | 3,73 × 10⁻⁹ |
| 100.000 | 13.731.140 | 1.023.580 | 266 | 2,24 × 10⁻⁸ |
| 1.000.000 | 136.131.140 | 7.817.688 | 1.578 | 7,45 × 10⁻⁹ |

Die Größe der GPU-Arrays wird zu Beginn und am Ende der laufenden
Ausgabe überprüft. Sie enthält den Graphen und den lokalen Zustand.
Die [Framework-Rechnung](https://github.com/SirGator/NERVA/blob/main/docs/research/cuda-activity.md)
ist unabhängig von der Länge der Vorgeschichte. Das beobachtete
GPU-Maximum umfasst alle Phasen des jeweiligen Prozesses einschließlich
Training und Treiber. Stichproben mit `nvidia-smi` alle 200 ms können
kurze Spitzen verpassen. Die zugehörigen Messzeilen enthalten je
Prozess dieselbe Stichprobenzahl und dasselbe beobachtete Maximum.
RSS ist der bisherige Höchststand des Prozesses nach der jeweiligen
Phase. Andere CPU-Aufgaben liefen gleichzeitig. Pro Größe liegt eine
Messung vor. Unterschiedliche Grade und Vokabulargrößen begrenzen
die Vergleichbarkeit.

## Speicher der aktuellen Sitzung

Die archivierten Tabellen oben stammen aus einer früheren Version.
Das [aktuelle Routing](https://github.com/SirGator/NERVA/commit/a321627b7627ab5f7a2a6268fff051861bb1c96c)
belegt drei zusätzliche FP32-Werte. Damit benötigt der Standardgraph
für eine einzelne Sitzung `4 × (10 N + 6 E + V + 20)` Byte in
Gerätearrays. Für den Millionengraphen mit vier Millionen Synapsen
ergibt die Rechnung 136.131.152 Byte. Die Zahl ist eine Projektion
auf das aktuelle Layout. Treiber, Trainingsdaten, zusätzliche
Zellmechanismen und Speicherreserven des Allokators sind ausgenommen.

`cargo run -- size direct 1000 135 16` liefert die Schätzung ohne GPU.
Auf der RTX 3060 bestätigte `neural_device` 424.620 Byte für diese
Größe und 8.816 Byte für 64 Neuronen, acht Tokens und Grad vier.
Beide Prüfungen umfassen Upload, Eingabe, freie Ausgabe und Replay.
Die Auswertung mit `--report` erkennt einheitlich archivierte Tabellen
mit 17 festen Werten. Gemischte Layouts scheitern an der Prüfung.
Neue Messungen verlangen 20 feste Werte.

~~~bash
cargo run --features cuda --example neural_device -- 64 8 4 4 8
cargo run --features cuda --example neural_device -- --reuse 1000 135 16 22 64
~~~

## Wiederholung

~~~bash
python3 -B docs/benchmarks/tools/direct_device.py
python3 -B docs/benchmarks/tools/direct_device.py --report docs/benchmarks/direct-device.tsv
~~~

[Einzelmessungen](direct-device.tsv) · [Testprogramm](../../examples/neural_device.rs) ·
[Ausgabevergleich mit trainierten Graphen](direct-replay.md)

## Aktualisierung bei fester Topologie

Der [zweite Durchlauf](direct-device-fixed.tsv) verwendet mit dem
[Framework ab d4a52ba](https://github.com/SirGator/NERVA/commit/d4a52ba)
einen aktualisierten Trainingspfad. Wenn der direkte Graph seine
Topologie behält, übernimmt das Framework die geprüften neuen Gewichte
und Zellparameter in die vorhandene Struktur. Die Projektion auf die
Eingangsbudgets bleibt erhalten. Bei einer Strukturänderung erfolgt
weiterhin ein Neuaufbau. Die kontinuierliche Ausführung spart zusätzlich
die bisher ungenutzte Momentaufnahme des Spike-Modus.

| Neuronen | Zuvor in Zielen/s | Jetzt in Zielen/s | Maximaler RSS jetzt in KiB |
|---:|---:|---:|---:|
| 1.000 | 1.108,85 | 1.354,30 | 277.988 |
| 100.000 | 69,75 | 209,98 | 877.612 |
| 1.000.000 | 5,35 | 14,80 | 6.879.984 |

Beim Millionennetz dauern die drei Updates zusammen 4,46 s. Der
Spitzenverbrauch sinkt von 7,46 auf 6,56 GiB. Alle protokollierten
Verluste, maximalen Logitabweichungen, Typenzahlen und Größen der
Gerätearrays stimmen mit dem ersten Durchlauf überein. Bei der freien
Ausgabe erzielt die Wiederholung 35,83 Tokens/s. Hier ändert sich
der Algorithmus nicht. Der Unterschied zum ersten Durchlauf zeigt,
dass einzelne Zeitmessungen schwanken.

Der Test `bounded_steps_match_graph_rebuild_with_fixed_and_disabled_edges`
vergleicht nach jedem der zwölf Updates je Variante auch feste und
abgeschaltete Kanten, Budgetgrenzen, Zellparameter, Ausführungszustand
und Optimierermomente mit dem vollständigen Neuaufbau. Die GPU-Läufe
mit Start 14401 reproduzieren nach 1.024 Updates alle Zahlen der
[Qualitätsmessung](direct-cuda.tsv) und alle freien Fortsetzungen
bytegenau, ausgenommen Zeit und Speicher. Die Trainingszeiten betrugen
21,67 s für Geschichten und 19,22 s für Bücher mit 272.876 bzw.
273.868 KiB maximalem RSS.

## Kompakte Vorlage und 16 Millionen Synapsen

Bei der direkten kontinuierlichen Ausführung liegen die kurzzeitigen
Zustände außerhalb des langfristigen Graphen. Bis zum nächsten
Struktureingriff ändern sich im Graphen nur die Synapsengewichte.
Die [kompakte Vorlage](../../src/model/rebuild.rs) sichert deshalb
für den normalen Fall vier Bytes pro Kante in der stabilen Reihenfolge
der Synapsen-IDs. Erst beim Export oder Struktureingriff rekonstruiert
sie den ursprünglichen Graphen. Importierte Graphen mit zusätzlichem
Lernrest oder Rekrutierungszeitpunkt und die älteren Referenzen behalten
die vollständige Vorlage. Ein Dateiexport kann temporär mehr Speicher
benötigen als der hier gemessene Ablauf ohne Export.

Der [dritte Durchlauf](direct-device-compact.tsv) reproduziert für
die drei bisherigen Größen alle protokollierten Verluste, Abweichungen,
Gerätearraygrößen und Tokenvielfalten. Der maximale RSS fällt für das
Millionennetz mit vier Millionen Synapsen von 6.879.984 auf 2.948.532
KiB, also um **57,1 %**. Der Vergleich umfasst die zwischenzeitlichen
Änderungen am Aufbau des Graphen. Die Einsparung ist deshalb keine
isolierte Messung einer einzelnen Codeänderung.

| Zellen | Synapsen | Max. RSS in KiB | Beobachtetes GPU-Maximum in MiB | Training in Zielen/s | Freie Tokens/s |
|---:|---:|---:|---:|---:|---:|
| 1.000 | 16.000 | 270.488 | 138 | 743,23 | 727,31 |
| 100.000 | 400.000 | 526.996 | 266 | 115,80 | 329,95 |
| 1.000.000 | 4.000.000 | 2.948.532 | 1.578 | 10,53 | 27,10 |
| 1.000.000 | 16.000.000 | 9.312.008 | 2.826 | 1,89 | 5,82 |

Auf derselben GPU lief gleichzeitig ein anderes Training. Die Zeitwerte
beschreiben die beobachtete Auslastung und sind mit den vorherigen
Läufen nur eingeschränkt vergleichbar. Die GPU-Maxima stammen aus
Stichproben des jeweiligen Prozesses. Die Sitzung des 16-Millionen-
Graphen hielt bei 32.768 Ein- und 32.768 Ausgabeports **424.131.140
Byte** in Gerätearrays. Der Prompt wich auf der GPU höchstens
9,31 × 10⁻¹⁰ in den Logits vom CPU-Ergebnis ab. Nach drei Updates
betrug der letzte gemessene Verlust 10,39719 Nats. Die 1.024 freien
Tokens enthielten 156 verschiedene IDs. Dieser Kurzlauf misst die
Ausführbarkeit. Über Langzeitstabilität, gelernte Sprache oder
den Ressourcenbedarf mit aktiven Strukturänderungen gibt er
keine Auskunft.

Der Test `compact_template_matches_original_graph_bytes_across_growth_and_restore`
prüft Checkpoints über acht Updates, einschließlich einer Geburt und
zweier Ladevorgänge. Der mit 1.024 Updates nochmals erzeugte
[Geschichtengraph](direct-stories.md) mit Start 13601 stimmt zudem
bytegenau mit der älteren Datei überein.

~~~bash
python3 -B docs/benchmarks/tools/direct_device.py --include-degree16
python3 -B docs/benchmarks/tools/direct_device.py --include-degree16 --report docs/benchmarks/direct-device-compact.tsv
~~~

## Neun Updates mit wiederverwendeten GPU-Indizes

Wir haben auf der RTX 3060 die unveränderlichen Indexlisten für
denselben Graphen wiederverwendet. Alle Lernparameter und der aktuelle
Zustand werden weiterhin aktualisiert. Der [Versuchsplan](direct-device-index-protocol.md)
legt die abwechselnde Reihenfolge und die Prüfung auf identische
numerische Ergebnisse fest. Jede Messung umfasst 198 Trainingsziele
über drei Phasen, einen Prompt und 128 frei zurückgeführte Tokens.
Die Zeitangaben in der Tabelle betreffen nur die letzten acht Updates,
da bei der ersten Ausführung beide Varianten die Indexlisten aufbauen.

| Synapsen | Reihenfolge | Neuaufbau in s | Wiederverwendung in s | Zeitersparnis |
|---:|---|---:|---:|---:|
| 4 Millionen | Neuaufbau zuerst | 14,0129 | 13,6400 | 2,66 % |
| 4 Millionen | Wiederverwendung zuerst | 13,9081 | 13,6248 | 2,04 % |
| 16 Millionen | Neuaufbau zuerst | 66,4585 | 65,4187 | 1,56 % |
| 16 Millionen | Wiederverwendung zuerst | 64,6921 | 63,9215 | 1,19 % |

Bei gleicher Größe stimmten die Prüfsummen aller vier Läufe überein.
Erfasst sind neun Verluste, sämtliche finalen Kantengewichte,
22 vollständige GPU-Logitvektoren für den Prompt, die 128 generierten
IDs und der abschließende Logitvektor. Der Zeitgewinn ist klein.
Weitere GPU-Trainingsläufe pausierten während der Messung. Die übrige
Systemlast blieb variabel. Zwei Wiederholungen erlauben keine genaue
Schätzung der Laufzeitstreuung.

Mit vier Millionen Kanten erreichten wir über alle neun Updates
12,62 bis 12,91 Trainingsziele pro Sekunde und bei der Generierung
38,28 bis 40,12 Tokens pro Sekunde. Die Messungen mit 16 Millionen
Kanten ergaben 2,65 bis 2,75 Ziele und 8,73 bis 9,03 Tokens pro
Sekunde. Der höchste RSS betrug 2,82 bzw. 8,94 GiB, der höchste
beobachtete GPU-Verbrauch pro Prozess 1.578 bzw. 2.826 MiB.
Im größeren Graphen stieg der maximale RSS mit Wiederverwendung
um etwa 61 MiB. Der Verlust blieb nahe ln(32.768). Der kleinere Graph
wiederholte dieselbe ID 128-mal, der größere erzeugte 48 verschiedene
IDs. Das bleibt ein technischer Versuch mit zufälligen Zielen.

[Messdaten](direct-device-index.tsv) prüfen oder neu erzeugen

~~~bash
python3 -B docs/benchmarks/tools/direct_device_index.py --report docs/benchmarks/direct-device-index.tsv
python3 -B docs/benchmarks/tools/direct_device_index.py
~~~
