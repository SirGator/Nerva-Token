# H95 · Mehr vorhersehbare Farbrufe im Text

[Versuchsplan](h95-density-protocol.md) · [Code](../../examples/context_density.rs) ·
[Rohdaten](h95-density.tsv) · [Auswerter](tools/h95_density.py)

## Welche Information wurde verändert?

> Mia zieht Rot, Jan Blau und Leo Rot. Nun ruft Mia Rot, Jan Blau und Leo Rot.

Im Farbspiel ziehen drei Personen unabhängig Rot oder Blau. Im
**Sparse**-Training ruft nur die dritte Person zuverlässig die gezogene
Farbe. Für die ersten beiden Rufe kommen alle vier Varianten gleich oft
vor. Im **Dense**-Training rufen alle drei ihre eigene Farbe. Damit steigt
die Zahl verlässlich gekoppelter Farbrufe von einem auf drei je 22
Zielübergänge. Alle Ziele behalten Gewicht eins. Auch andere Beziehungen
wie die Reihenfolge der Namen bleiben im Text erhalten.

Der Rust-Test zählt die Häufigkeit jedes zusammenhängenden Tokenfensters
der Länge eins bis elf. Für jede dieser Längen stimmen die Verteilungen
zwischen beiden Trainingsmengen exakt überein. Erst bei Länge zwölf
enthält ein Fenster eine gezogene Farbe und den zugehörigen späteren
Ruf. Dense wiederholt 64 verschiedene Folgen je viermal, Sparse enthält
256 verschiedene Folgen. Die Zahl verarbeiteter Ziele liegt bei beiden
nach 1.024 Updates bei 90.112 pro Modell.

## Warum der Paarvergleich zählt

Im Test treten neue Namensgruppen auf. Alle drei Personen rufen die
passende Farbe. Für jede Antwort vergleichen wir zwei Fälle mit genau
einem geänderten Hinweis im vorgegebenen Präfix. Beispielsweise ändern
wir nur Leos gezogene Farbe. Die vorangehenden Antworten von Mia und
Jan bleiben gleich. Der höchste Score über alle 18 Tokens muss einmal
Rot und einmal Blau ergeben. Wer immer dieselbe Farbe wählt, erreicht
50 % Einzeltreffer und kein korrektes Paar.

## Abruf nach 16 Trainingsdurchgängen

**Bei 128 Neuronen verbessert die höhere Dichte den dritten Ruf in
keiner der fünf Initialisierungen.** In jedem der 160 Paare traf das
Modell bei beiden Trainingsvarianten zweimal dieselbe Entscheidung.

| Neuronen | Training | Paare Ruf 1 | Paare Ruf 2 | Paare Ruf 3 | Einzeltreffer Ruf 3 |
|---:|:---|---:|---:|---:|---:|
| 128 | Sparse | 0/160 | 0/160 | 0/160 | 160/320 |
| 128 | Dense | 1/160 | 0/160 | 0/160 | 160/320 |
| 1.000 | Sparse | 0/96 | 1/96 | 0/96 | 96/192 |
| 1.000 | Dense | 0/96 | 5/96 | 4/96 | 100/192 |

Im Anschluss mit 1.000 Neuronen gewann Dense beim dritten Ruf je
Initialisierung 1, 3 und 0 der jeweils 32 Paare hinzu. Das ergibt
**+4,17 Prozentpunkte** im Mittel. Die vier vollständigen Paare
waren zugleich die einzigen vier mit wechselnder Antwort. Die übrigen
92 Paare zeigen, wie selten der passende Hinweis die Entscheidung änderte.

## Was die Schreibung beiträgt

Die Tabelle zeigt den mittleren Verlust je Testziel in Nats. Für die
letzte Spalte durchlief das trainierte Modell die Testfolgen erneut
mit Schreibskala null. Die Gewichte blieben gleich.

| Neuronen | Training | Vor Training | Nach Training | Schreibung aus |
|---:|:---|---:|---:|---:|
| 128 | Sparse | 2,99627 | 0,91815 | 1,03073 |
| 128 | Dense | 2,99627 | 0,92820 | 1,04358 |
| 1.000 | Sparse | 2,98358 | 0,98843 | 1,02396 |
| 1.000 | Dense | 2,98358 | 0,99832 | 1,03323 |

Ohne Schreibung war bei allen vier Varianten der Verlust höher und
kein Farbpaar vollständig richtig. Beim dritten Ruf lag der mittlere
Scoreabstand der richtigen zur anderen Farbe dann betragsmäßig unter
0,000001. Mit Schreibung erreichte er bei 1.000 Neuronen 0,00502
für Sparse und 0,00871 für Dense. Das Modell reagiert damit in seinen
Scores auf die gezogene Farbe, auch wenn die führende Antwort meist
gleich bleibt. Der Gesamtverlust allein kann diesen Unterschied verdecken.

Die Stichprobe umfasst fünf bzw. drei unabhängig initialisierte Netze.
Die Paare desselben Netzes teilen dessen Gewichte. Mit höherer Dichte
ändern sich auch die Wiederholungsrate ganzer Folgen und die
Vorhersagbarkeit der ersten beiden Rufe. Der Pilot prüft diese
gemeinsame Änderung unter vorgegebenem Präfix. Eine Aussage über
freie Textgeneration lässt sich daraus nicht ableiten.

## Reproduktion

```bash
cargo test --locked --example context_density
python3 -B -m unittest discover -s docs/benchmarks/tools -p test_h95_density.py
python3 -B docs/benchmarks/tools/h95_density.py docs/benchmarks/h95-density.tsv
JOBS=6 bash docs/benchmarks/tools/h95_density_reproduce.sh
```

Der letzte Befehl trainiert alle 16 Modelle neu und vergleicht die
Ausgabe byteweise mit den archivierten 12.288 Einzelvorhersagen.
