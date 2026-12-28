# Einmalige Entscheidung und laufende Verarbeitung

Die [lokal entwickelte Schaltung](direct-local-maturation.md) scheitert
an der zweiten von zwei unmittelbar aufeinanderfolgenden Aufgaben.
Ohne Unterbrechung gelingen **3 von 640 Paaren**. Mit Neustart zwischen
den Sätzen sind es 626. Damit wird der bisherige Erfolg ab Ruhe auf
18 von 20 neuen Graphen vollständig reproduziert. Ein einsatzfähiger
fortlaufender Generator bleibt offen.

## Diagnose am selben Netz

Jede erste Antwort und das Folgetoken werden zurückgeführt, auch bei
einer falschen Wahl. Der zweite Hinweis wird von außen als neue Eingabe
präsentiert. Alle übrigen Details stehen im
[vorab festgelegten Verfahren](direct-local-continuity-protocol.md).
Jede Zeile umfasst 20 unabhängige Starts, zwei Zuordnungen und alle
16 geordneten Paare. Die erste Aufgabe ist pro Ausgangslage viermal
enthalten. Sie entspricht 158 von 160 verschiedenen Einzelentscheidungen
einschließlich Punkt im normalen Betrieb.

| Zustand nach der ersten Folge | Beide richtig / 640 | Zweite richtig / 640 | Alle Paare / 20 |
|---|---:|---:|---:|
| Unverändert | 3 | 3 | 0 |
| Vollständiger Neustart | 626 | 632 | 18 |
| Ein Tick ohne Eingabe | 1 | 1 | 0 |
| Sechs Ticks ohne Eingabe | 0 | 0 | 0 |
| 24 Ticks ohne Eingabe | 0 | 0 | 0 |
| 96 Ticks ohne Eingabe | 0 | 0 | 0 |
| Nur Spuren gelöscht | 11 | 11 | 0 |
| Zellaktivität und Schreibdetektoren zurückgesetzt | 27 | 27 | 0 |
| Ab Beginn keine neuen Spuren | 12 | 12 | 0 |

Keine Maßnahme außer dem vollständigen Neustart erreicht den
vorgegebenen Zugewinn von 64 Paaren und 14 Siegen. Keine der
Beobachtungen erlaubt es, das Scheitern allein einer Spur oder
dem Zellzustand zuzuschreiben. Die Eingriffe sind ausschließlich
Diagnosen. Ein Neustart zwischen Sätzen gehört nicht zur
angestrebten Architektur.

Bei unverändertem Lauf gelingen eine von 160 Wiederholungen und zwei
von 480 Änderungen. Für eine gegebene Vorgeschichte gibt das Netz bei
vier verschiedenen zweiten Eingaben im Mittel 1,1375 verschiedene
Antwortfolgen aus. Nach 96 stillen Ticks ist es stets nur eine.
Daraus folgt keine Gleichheit der internen Zustände. Für den nächsten
Versuch sind sowohl zelluläre Unterschiede als auch deren Übertragung
zur Entscheidung zu messen.

## Reproduktion

[Ausgaben aller fünf Zellen, Tickzahlen und Laufdaten](direct-local-continuity).
40 Prozesse mit 158,35 CPU-Sekunden und maximal 19.748 KiB RSS je Prozess.
Der Prüfer rekonstruiert alle Ausgaben, kontrolliert die gemeinsamen
Anfänge und verlangt nach einem Reset dieselben Werte wie ab Ruhe.

~~~sh
cargo build --release --locked --example neural_signal --features checkpoint
python3 -B docs/benchmarks/tools/direct_local_continuity.py
python3 -B docs/benchmarks/tools/direct_local_continuity.py --collect /tmp/new-local-continuity
~~~
