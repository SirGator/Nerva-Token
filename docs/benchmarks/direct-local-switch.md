# Die Farbentscheidung scheitert an der geforderten Wechselwirkung

**Kein Graph löst die vier geübten Fälle vollständig.** Die
[Einstellung für die Tiersätze](direct-local-spacing.md) löst 24
von 160 einzelnen Aufgaben. 82 Mal folgt zu früh ein Punkt, 29 Mal
gibt es keinen eindeutigen Sieger. Auch wenn man nachträglich nur
die beiden Farben vergleicht, bleiben 64 Gleichstände. Damit ist die
Konkurrenz mit dem Punkt nur ein Teil des Problems.

## Kontrolle der beiden Hinweise

Auf „weiß gleich“ soll „weiß .“ folgen und auf „weiß anders“ die
Folge „schwarz .“. Für Schwarz vertauschen sich die Antworten.
Die zweite Kopie jedes Graphen lernt alle vier Gegenentscheidungen.
Alle vier Fälle sind im Training enthalten. Die [Erfolgskriterien](direct-local-switch-protocol.md)
betreffen Lernbarkeit. Die Eingaben wurden hier nicht zurückgehalten.

| Bedingung | Farbwort und Punkt / 160 | Bei Vergleich nur der Farben / 160 | Farbgleichstände | P beider Folgewörter |
|---|---:|---:|---:|---:|
| Lokal gelernt | 24 | 49 | 64 | 29,99 % |
| Zufällige Quellwahl | 0 | 80 | 0 | 1,18 % |
| Neue E gesperrt | 0 | 64 | 32 | 0,08 % |
| Neue I gesperrt | 1 | 46 | 70 | 1,87 % |
| Kein gelernter Grundstrom im Test | 27 | 27 | 105 | 45,68 % |
| Keine neuen Kurzzeitspuren | 24 | 49 | 64 | 29,99 % |
| I vertauscht, Lauf 1 | 10 | 44 | 70 | 19,15 % |
| I vertauscht, Lauf 2 | 11 | 45 | 69 | 18,62 % |
| I vertauscht, Lauf 3 | 12 | 47 | 69 | 20,24 % |
| I vertauscht, Lauf 4 | 10 | 44 | 72 | 17,74 % |

Beim Ziehen mit Faktor 0,09375 erhöhen die ursprünglichen hemmenden
Quellen die Wahrscheinlichkeit gegenüber dem Mittel der Vertauschungen
um 11,05 Prozentpunkte bei 19 von 20 siegreichen Starts. Das eigene
Kriterium für diesen Unterschied ist erfüllt. Auch eine Verteilung,
die beiden Farben dieselbe Wahrscheinlichkeit zuweist, kann je nach
Punktwahl fast 50 % erreichen. Dieses Maß allein ist daher zu schwach.

Bei keiner der 40 Zuordnungen hat die richtige Farbe für alle vier
Eingaben einen strikt positiven Vorsprung vor der Gegenfarbe. Die
mittlere gemischte Komponente der gelernten Ausgänge beträgt
−0,0000029 Logit-Einheiten. Die [mathematische Bedingung](https://github.com/SirGator/NERVA_Math/blob/main/src/NERVA/Dynamics/Interaction.lean)
verlangt für vier richtige Farbentscheidungen mit Abstand m eine
gemischte Komponente von mindestens m. Ob diese Information bereits
vor den Ausgängen fehlt, wird separat geprüft.

## Reproduktion

[Logits und Eingriffe](direct-local-switch). Alle fünf direkten
Ausgänge bleiben aktiv. Bei einer falschen ersten Wahl wird die
bedingte Punktwahrscheinlichkeit auf einer unabhängigen Trajektorie
mit richtigem Farbreiz bestimmt. Die freie Folge bleibt unkorrigiert.
40 Prozesse, 45,83 CPU-Sekunden zusammen und maximal 19.540 KiB RSS
je Prozess. Der Tiersatzlauf mit Start 15726 und Zuordnung 0 bleibt
nach der gemeinsamen Zeitsteuerung bytegleich.

~~~sh
cargo build --release --locked --example neural_signal --features checkpoint
cargo test --release --locked --example neural_signal --features checkpoint local_pairing
python3 -B docs/benchmarks/tools/direct_local_switch.py
python3 -B docs/benchmarks/tools/direct_local_switch.py --collect /tmp/new-local-switch
~~~
