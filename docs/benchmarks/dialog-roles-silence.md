# Die erlernte Wartezeit verändert die Rollenwahl

**9 von 120 unbekannten Paaren** überstehen beide Reihenfolgen,
beide Hinweise und alle drei Pausen von 0, 6 und 24 Takten.
Die Graphen hatten die beiden positiven Testdauern nie geübt.
Kein Start erreicht die geforderten vier von sechs Paaren.
Das [vorab festgelegte Kriterium](dialog-roles-silence-protocol.md)
verlangte mindestens 16 erfolgreiche Starts.

## 100 Trainingsläufe

Pro Spalte mit einer Dauer zählen alle vier Ausgaben je unbekanntem
Paar, maximal 120. Die letzten Spalten verlangen alle zwölf Ausgaben
auf demselben Paar. Die 20 Startgraphen sind zwischen den Bedingungen
gepaart. Ein unbekanntes Paar besteht aus zwei bekannten Zeichen.

| Erfahrung | Sofort | 6 Takte | 24 Takte | Alle, neu / 120 | Alle, geübt / 180 |
|---|---:|---:|---:|---:|---:|
| Sofort |111|11|0|0|0|
| Immer 12 |0|15|1|0|0|
| Gemischt mit 6 und 24 |11|14|21|7|89|
| Andere Dauern |14|15|21|9|82|
| Andere Dauern ohne Spuren |15|14|24|10|79|

Bei anderen Dauern erreicht die erste Rolle sofort 210/240 und die
zweite 120/240. Nach 24 Takten sind es 135 und 180. Ähnliche
Gesamtzahlen (330 und 315 von 480) verdecken diese Verschiebung.
Ohne Hinweis liefern die Graphen nach der ersten Trainingsstufe
240/240 richtige erste Zeichen und am Ende 237/240. Sie haben also
die einfachere Auswahl weitgehend erhalten. Die Leistung bei geübten
Paaren lässt ebenfalls Raum für besseres Training.

## Nachträgliche Prüfung der eingefrorenen Zustände

Der feste Abstand von zwölf Takten war kein primärer Prüfpunkt. Auf
genau dieser Dauer lösen die damit trainierten Graphen 136/180
geübte und 31/120 neue Paare vollständig. Ohne Pause lösen dieselben
Graphen nur vier geübte und kein neues Paar. Der genaue
Ausgabezeitpunkt beeinflusst hier die Messung erheblich.

Weitere Messung bei 16 Dauern bis 128 Takte ohne zusätzliche Updates.
Nach 64 Takten löst keine der fünf Bedingungen ein unbekanntes Paar
vollständig. Bei **anderen Dauern** bleibt nach Löschen der schnellen
Synapsenspuren unmittelbar vor dem Auswahlreiz die Zahl gelöster
Paare bei 0, 6 und 24 Takten genau 14, 15 und 21. Nach Löschen von
Zellaktivität und lokaler Auslösehistorie bleiben zu allen drei
Zeitpunkten null. Die Eingriffe prüfen die Wirkung am jeweiligen
Zeitpunkt. Sie schließen frühere Wirkungen der Spuren nicht aus.

Alle Graphen nutzen die [direkten Ein- und Ausgänge](dialog-roles-density.md)
mit vier Takten je Reiz. Eine Pause erzeugt weder einen Tokenreiz
noch einen Hilfsverlust. Die Ableitungen laufen durch die freien
Netzwerktakte. Alle zusätzlichen Pausenbedingungen haben je
564.480 Takte, die Referenz 288.000. Die Diagnose `timeline` liest
den gespeicherten Graphen ohne Kenntnis der Aufgabenregel. Eine
Zeile besteht aus Präfix in UTF-8-Hex, Taktzahl, Eingriff und Suffix
in UTF-8-Hex, getrennt durch Tabulatoren. Die Ausgabe enthält die
Uhr und die Werte sämtlicher Ausgänge. Alle überlappenden Prüfungen
liefern dieselben Sieger wie bei der ursprünglichen Messung.

## Aufwand und Reproduktion

[100 Lernkurven und vollständige Ausgabewerte](dialog-roles/silence.json.gz)
mit 275,98 CPU-Sekunden einschließlich Zwischenmessungen und
maximal 82.412 KiB Prozess-RSS. Die 400 unabhängigen Aufrufe zur
freien Ausgabe kosteten 2,05 CPU-Sekunden, maximal 84.908 KiB.
[Nachmessung der 100 Endstände](dialog-roles/retention.json.gz)
mit 11,88 CPU-Sekunden und maximal 95.984 KiB. Darin sind die
Sieger inklusive Gleichständen und die Prüfsummen der Modelle
aufgezeichnet. Die Messprozesse liefen mit bis zu fünf parallelen
Aufrufen auf dem Ryzen 9 7900X.

~~~sh
tools=docs/benchmarks/tools
d=docs/benchmarks/dialog-roles
python3 -B "$tools/dialog_role_pauses.py" "$d/silence.json.gz"
python3 -B "$tools/dialog_role_retention.py" "$d/silence.json.gz" "$d/retention.json.gz"

cargo build --locked --release --example neural_dialog --features checkpoint
bin=target/release/examples/neural_dialog
root=$(mktemp -d)
python3 -B "$tools/dialog_role_pauses.py" "$root/train.gz" --train "$root/run" --binary "$bin"
python3 -B "$tools/dialog_role_retention.py" "$root/train.gz" "$root/test.gz" --root "$root/run" --binary "$bin"
~~~
