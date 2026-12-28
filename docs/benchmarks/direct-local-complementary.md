# Ergänzende Auswahl an direkten Tokenausgängen

**Der starke Vorteil bei Sensory überträgt sich hier nur teilweise.**
Bei gleichzeitiger Bildung aller 16 Kontakte steigen die korrekten
Antworten um 239 von 10.240. Zwölf von 20 Grundgraphen gewinnen. Beides
liegt unter der [vorab vereinbarten Schwelle](direct-local-complementary-protocol.md)
von 512 und 14. Bei vier Kontakten pro Gelegenheit sinkt die Zahl
korrekter Antworten um 23. Die Wahl der hemmenden Quellen ist dagegen
auch in dieser Sprachaufgabe wirksam.

## Gleiche lokale Regel für zwei Modelle

Token verwendet dieselbe [Framework-Funktion](https://github.com/SirGator/NERVA/blob/7bb5700/src/development/complementary.rs)
wie der [spikende Bildversuch](https://github.com/SirGator/NERVA_Modell/blob/c18682c/research/token_ports/refinement-residual-sources.md).
Beim Aufbau mehrerer Kontakte an derselben Zelle wird nach jeder
Quellwahl 1/16 ihres geschätzten linearen Beitrags zum lokalen Signal
abgezogen. Die Referenz wählt dieselbe Anzahl ohne Abzug. Die späteren
Gewichtsänderungen verwenden in beiden Fällen die gemessene Reaktion.
Die neuen Kontakte gehören zum rekurrenten Graphen und starten bei
Gewicht null. Der Beitrag wird ausschließlich für die Wachstumsauswahl
geschätzt. Die freien Antworten brauchen keine zusätzliche Auslese.

20 neue Graphen 16006 bis 16025, je zwei entgegengesetzte Zuordnungen,
[Aktivitätsfaktoren 0,60 und 0,50 mit wechselnden Abständen](direct-local-delay.md).
Bei der Prüfung sind Aufgabentyp und Wartezeit innerhalb der Sitzung
gemischt. Jeder der vier Abstände tritt je Modell 64-mal auf.
Farbe und Punkt werden frei erzeugt und wieder eingegeben. Es gab
keinen Gleichstand. Die zeitlichen Eingaben unterscheiden sich vom
vorherigen Versuch mit nur einem Abstand pro Sitzung.

| Wachstum je Empfänger | 0 Ticks | 1 | 2 | 4 | Vollständig / 10.240 | Vorzeitiger Punkt |
|---|---:|---:|---:|---:|---:|---:|
| Einzeln alle 32 Epochen | 1.662 | 2.474 | 2.530 | 2.129 | 8.795 | 799 |
| Vier ohne Abzug | 1.795 | 2.491 | 2.560 | 2.114 | 8.960 | 712 |
| Vier mit Abzug | 1.771 | 2.497 | 2.559 | 2.110 | 8.937 | 715 |
| 16 ohne Abzug | 1.799 | 2.357 | 2.397 | 2.053 | 8.606 | 667 |
| 16 mit Abzug | 1.804 | 2.462 | 2.452 | 2.127 | 8.845 | 599 |
| 16 mit Abzug, neue E gesperrt | 78 | 64 | 12 | 0 | 154 | 2.638 |
| 16 mit Abzug, neue I gesperrt | 1.764 | 2.330 | 2.264 | 1.889 | 8.247 | 620 |

Alle Modelle entwickeln 80 Kontakte. Bei 16 gleichzeitigen Kontakten
steigt die mittlere Zahl neuer Kontakte mit positivem Betrag von 70,83
auf 73,65, darunter 27,68 bzw. 28,93 hemmende. Mit Abzug führen vier
Vertauschungen ihrer Quellidentitäten bei unveränderten Gewichten zu
8.382, 7.939, 7.842 und 8.305 richtigen Antworten. Die ursprüngliche
Zuordnung gewinnt im Mittel 728 Antworten und auf 16 von 20 Graphen.
Der Effekt der Vertauschung kann über den rekurrenten Graphen weitere
Zellen betreffen. Er belegt keinen Vorteil der konkreten Auswahlregel
gegenüber anderen Lernregeln.

Keine Variante erreicht 95 % bei jedem Abstand. Die Gruppen von vier
erhalten alle 128 Epochen eine Gelegenheit zum Wachstum. Größere Gruppen
führen zu früherem Einbau und mehr Gelegenheiten für die gleichen
Kontakte zur Anpassung. Der [Folgeversuch](direct-local-context-protocol.md)
prüft das Zurücksetzen der Zellzustände vor jedem Trainingssatz.

## Reproduktion

[Reihenfolgen, Entscheidungen, Gewichte und Prozessmessungen](direct-local-complementary).
Die Prüfung rekonstruiert die gemischten Folgen, alle Treffer sowie
die Wirkung der Sperren und der Quellvertauschungen auf die Kontaktlisten.
40 Prozesse auf CPU, zusammen 773,64 CPU-Sekunden, höchstens 19.732 KiB RSS
pro Prozess. Das Framework wird ab Version
[7bb5700](https://github.com/SirGator/NERVA/commit/7bb5700) benötigt.

~~~sh
cargo build --locked --release --example neural_signal --features checkpoint
python3 -B docs/benchmarks/tools/direct_local_complementary.py
python3 -B docs/benchmarks/tools/direct_local_complementary.py --collect /tmp/new-complementary --jobs 6
~~~
