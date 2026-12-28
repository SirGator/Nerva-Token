# Ungereizte Eigenaktivität vor dem ersten Wort

Der ausgewählte freie Rechenschritt vor dem ersten Wort erhöht die
Trefferzahl ab Tiername aus Ruhe von 153 auf 165 von 320. Sieben
Grundgraphen gewinnen. Bei vorgegebenem Modalverb gehen dagegen
23 erste Antworten verloren. Der [vorab gesetzte Maßstab](direct-local-rest-protocol.md)
ist verfehlt.

## Gleicher gespeicherter Graph mit unterschiedlich langer Startphase

Für jeden der 20 neuen Grundgraphen mit zwei Verbzuordnungen und
sechs Konfigurationen trainieren wir einmal und starten danach von
identischen Parametern. In den Sitzungen laufen nur vor dem ersten
Wort zusätzliche Ticks. Jeder Einzelversuch bekommt seinen eigenen
Vorlauf. Die Wahl auf sechs separaten Entwicklungsgraphen bevorzugte
eine rotierende Mischung, gleichmäßige Verstärkung und einen freien
Tick. Kein Eingangsneuron wird in dieser Zeit extern angeregt.

| Vorlauf | Start ab Tier / 320 | Start mit Modalverb / 320 | Strom ab Tier / 10.240 | Strom mit Modalverb / 10.240 |
|---|---:|---:|---:|---:|
| 0 | 153 | 287 | 8.429 | 10.140 |
| 1 | 165 | 264 | 8.433 | 10.137 |
| 48 | 79 | 86 | 8.407 | 10.110 |

Gepaarter Unterschied bei den ersten Fortsetzungen ab Tiername
+3,75 Prozentpunkte mit deskriptivem 95-%-Perzentilintervall
von −0,31 bis +8,13 über 10.000 Ziehungen ganzer Grundgraphen.
Keine der sechs Konfigurationen erreicht mit einem der zehn
Zeitpunkte 95 % in allen vier Aufgaben. Bei steiler Freisetzung und
schwacher innerer Erregung der Mischung sind ohne Vorlauf 10.000
Fortsetzungen im freien Strom richtig und aus Ruhe keine. Mit 48
Ticks sind es 9.999 und wiederum keine.

Das ist eine Kontrolle der Eigenaktivität **vor** dem ersten Reiz.
Sie klärt nicht, wie lange ein bereits eingetroffener Reiz wirken
sollte. Ein ununterbrochener Vierwortsatz braucht zwölf Ticks.
Eine Sitzung mit 256 Sätzen und einem zusätzlichen Starttick kostet
3.073 Ticks. Bei 256 separaten Starts wären es 3.328.

## Reproduktion

[Wortfolgen, Kontaktlisten und Tickzahlen](direct-local-rest).
72 Auswahlprozesse mit 375,437 CPU-Sekunden und höchstens 22.296 KiB
RSS, 240 Prüfprozesse mit 1.275,367 CPU-Sekunden und höchstens
23.116 KiB RSS je Prozess. Der Prüfer fordert für jede Vorlaufdauer
dieselben Kontakte, dieselben Gewichte und die erste Antwort des
entsprechenden Einzelversuchs.

~~~sh
cargo build --locked --release --example neural_signal --features checkpoint
python3 -B docs/benchmarks/tools/direct_local_rest.py
python3 -B docs/benchmarks/tools/direct_local_rest.py --collect /tmp/new-rest --jobs 6
~~~
