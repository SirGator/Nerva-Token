# Aus lokalen Kontakten entsteht ein gemeinsam trainierbares Wortnetz

Auf den 20 neuen Grundgraphen gelingen **10.231 von 10.240 freien
Fortsetzungen** im Strom. Aus Ruhe sind es **257 von 320**. Alle
63 Fehler aus Ruhe passieren bei der ersten Wortentscheidung. Das
[relative Ziel](direct-local-joint-protocol.md) gegenüber weiterem
lokalem Lernen wird erreicht, die Grenze von 95 % in allen vier
Aufgaben wird verfehlt.

## Was wird gelernt?

In der [Wortwelt](direct-local-stories.md) mit acht Tiernamen, acht
Tierverben, vier Modalverben und einem Punkt sind die 21 Eingänge und
21 Ausgänge feste Zellen unter 256 Neuronen. Am Anfang gehen keine
Kanten zu den Ausgängen. Jeweils 64 Epochen entwickelt sich der Graph
mit der bisherigen lokalen Quellwahl, Anpassung der neuen Gewichte
und Grundströme. Danach trainieren wir die Synapsengewichte,
Grundströme und den Aktivitätserhalt im selben Graphen mit dem
Sprachverlust über 128 Epochen Konsolidierung und 64 Epochen
Feinabstimmung. Der Versuch isoliert die Bildung von Ausgangskontakten
bei fester Zellzahl. Es gibt keine nachgeschaltete Ausgabematrix.

Bei der Auswahl auf 16338 bis 16343 nach dem schlechtesten der vier
Maße gewinnt das [steile Profil](direct-local-flow.md) mit vier
Sätzen pro Verlauf in den beiden späteren Phasen und Basislernrate
0,004. Damit gelten 0,002 und 0,0008. Die gemeinsamen Updates
verarbeiten je Epoche sechs Gruppen mit 90 Übergängen, davon 72
mit Lernziel. Der letzte Punkt je Gruppe ist nur noch Ziel. Die
lokale Referenz verarbeitet alle 96 Wörter einschließlich der sechs
letzten Punkte. Nach der gemeinsamen Entwicklung bleiben Aufgaben,
Schlüssel der Durchmischung, 24 Übungssätze pro Epoche und Anzahl
der Lernziele gleich. Die Rechenkosten unterscheiden sich.

## Unabhängige Prüfung auf 16344 bis 16363

Jede Zeile fasst zwei Verbzuordnungen pro Grundgraph zusammen. Beim
freien Start wird ein Tier vorgegeben, dann wählt das Netz drei
Wörter. Bei den Paaren folgt dem Tier das beim Lernen ausgelassene
Modalverb. Der Strom führt jede eigene Ausgabe einschließlich des
Punktes wieder zu und setzt den Zustand vor dem nächsten Tier fort.
Nur die Einzelversuche und der Beginn eines Messblocks starten aus
Ruhe. Die jeweils stärkste Aktivität entscheidet unter allen 21 Wörtern.

| Ausbildung oder Eingriff | Start / 320 | Paar / 320 | Strom ab Tier / 10.240 | Strom ab Paar / 10.240 |
|---|---:|---:|---:|---:|
| Lokal bis 64 | 0 | 226 | 6.286 | 7.201 |
| Lokal bis 256 | 0 | 285 | 9.701 | 9.250 |
| Gemeinsam bis 192 | 143 | 320 | 10.214 | 10.240 |
| Gemeinsam bis 256 | 257 | 320 | 10.231 | 10.240 |
| Nur lokale Kontaktliste übernommen | 126 | 320 | 10.214 | 10.240 |
| Zufallsquellen bei gleicher Polarität | 234 | 318 | 9.456 | 10.240 |
| Ohne Schreiben im Betrieb | 257 | 320 | 10.231 | 10.240 |
| Neue E gesperrt | 4 | 5 | 182 | 189 |
| Neue I gesperrt | 251 | 320 | 9.811 | 9.973 |

Bei den vier gleich gewichteten Maßen gewinnt das gemeinsame Training
auf allen 20 Graphen im Mittel 26,52 Prozentpunkte gegenüber dem
lokalen Vergleich. Das deskriptive 95-%-Intervall aus der Wiederziehung
ganzer Graphen liegt bei 23,22 bis 29,60. Fünf Graphen lösen mit
beiden Zuordnungen sämtliche Hauptaufgaben fehlerfrei. Die
durchschnittlichen negativen Logwahrscheinlichkeiten bei den 24
bekannten Einzelsätzen fallen von 3,047 / 1,937 / 1,740 auf
1,807 / 0,100 / 0,022 für Modalverb, Tierverb und Punkt. Die freie
Prüfung akzeptiert jedes der vier Modalverben, der Verlust bewertet
das jeweils gegebene.

## Welche lokale Wirkung bleibt?

* Die 775 zusätzlichen vollständigen Sätze gegenüber Zufallsquellen
  im Strom verteilen sich auf nur sechs positive Graphen. Auch die
  687 zusätzlichen Sätze gegenüber gesperrten I betreffen nur drei.
  Beide Vergleiche verfehlen die Vorgabe von 14 Graphen. Bei der
  E-Sperre gehen 20.100 Folgen verloren, alle 20 Graphen verlieren.
* Setzt man die neuen Gewichte und erlernten Grundströme vor der
  Konsolidierung auf null, gelingen fast gleich viele Folgen im
  Strom, aber 131 freie Starts weniger. Die beiden Parametergruppen
  sind in dieser Kontrolle gemeinsam verändert.
* Ohne schnelle Schreibvorgänge ändern sich im freien Strom 24
  Wortentscheidungen bei gleicher Zahl vollständiger Folgen. Für
  diese kurzen Aufgaben ist kein Qualitätsgewinn durch das
  fortlaufende Schreiben belegt. Die Verluste in der Messdatei
  werden für alle Bedingungen mit der regulären Schreibregel an
  den bekannten Einzelsätzen ermittelt. Die Schreibpause betrifft
  ausschließlich die Generierung.

## Reproduktion und gespeichertes Modell

[Messungen](direct-local-joint) mit vollständigen Wortfolgen, Kontakten,
Lernverlusten und Prozessdaten. Die 96 Auswahlprozesse benötigen
417,94 CPU-Sekunden, die 160 Prüfprozesse 705,24. Maximaler RSS pro
Prozess 20.400 bzw. 21.344 KiB. Der Prüfer rekonstruiert jeden Erfolg
aus den erzeugten Wörtern und prüft die Quelllisten und Eingriffe.

~~~sh
cargo build --release --example neural_signal --locked --features checkpoint
python3 -B docs/benchmarks/tools/direct_local_joint.py
python3 -B docs/benchmarks/tools/direct_local_joint.py --collect /tmp/new-joint --jobs 7
p=target/release/examples/neural_signal
"$p" --local-pairing transfer stories onset flow joint 16344 0 steep/4/4 joint save /tmp/animals.nvt
printf 'Hunde\nKatzen\n' | "$p" --stream-words /tmp/animals.nvt signed 3
~~~

Die erste Instanz erzeugt hier „wollen bellen.“ und „wollen miauen.“.
Das Vokabular und der Satzbau sind eng begrenzt. Die Tests messen
weder längere Erzählungen noch allgemeine Sprachqualität.
