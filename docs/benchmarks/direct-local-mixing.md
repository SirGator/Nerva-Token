# Gemeinsame Wirkung von Übertragung, Hemmung und Rechendauer

Auf neuen Graphen entstehen erstmals einzelne Zellen, die beide Hinweise
in der benötigten Richtung unterscheiden können. Die lokale Lernregel
löst die [Farbaufgabe](direct-local-switch.md) damit nur in einem von
40 trainierten Modellen vollständig. Bei keinem der 20 Starts gelingen
beide Wörterbücher. Der Befund betrifft vier bekannte Kombinationen.

## Vor der ersten neuen Synapse

Nach dem [vorab festgelegten Verfahren](direct-local-mixing-protocol.md)
wählten wir unter 320 Einstellungen auf zehn Starts eine Kombination.
Anfangsgewichte erregender Quellen mal 7, hemmender mal 17, Übertragung
x · sigmoid(−2 + 16x), sechs Ticks je Wort. Das erfordert doppelt so
viele Netzschritte wie die Referenz. Die 246 möglichen Quellen bleiben
für alle Ausgänge offen. Für die spätere Auswahl werden keine
Zellidentitäten übernommen.

| Variation | D > 0,01 Auswahl / 10 | D > 0,01 Prüfung / 20 | D > 0 Prüfung / 20 | Median D Prüfung |
|---|---:|---:|---:|---:|
| Referenz | 0 | 0 | 0 | −0,000028 |
| Nur Anfangsstärken 3 und 7 | 0 | 0 | 0 | −0,000051 |
| Nur Übertragung (−4, 32) | 0 | 0 | 0 | −0,000005 |
| Nur Dauer, zwei Ticks | 0 | 0 | 0 | 0 |
| Gemeinsam | 3 | 6 | 16 | 0,002871 |

D ist der schlechtere der zwei besten Abstände nach Multiplikation der
Quellaktivität mit dem Vorzeichen des Kontakts. Jede Diagonale muss
sich gegen die andere durch eine Schwelle abgrenzen lassen. Das prüft
eine Eigenschaft einzelner Zellen. Es setzt weder eine lineare Summe
vieler Zellen voraus noch berücksichtigt es die zusätzliche Übertragung
auf dem Weg zur Ausgabe. Die geforderten 16 von 20 mit D > 0,01 werden
verfehlt. Die einzeln ausgewählten Varianten erlauben keinen Schluss
auf die Notwendigkeit jeder einzelnen Änderung der Kombination.

## Nach 256 lokalen Lerndurchgängen

Zwei entgegengesetzte Zuordnungen je Start. Jede Auswertung umfasst
vier unabhängige Eingaben mit freier Fortsetzung über alle fünf Neuronen.
Die Spalte zur Farbwahl betrachtet zusätzlich nur den strikten Vergleich
der beiden Farbaktivitäten. Gleichstand zählt als Fehler.

| Eingriff | Richtige Folge / 160 | Ziel vor anderer Farbe / 160 | Beide Zuordnungen / 20 |
|---|---:|---:|---:|
| Referenz | 18 | 47 | 0 |
| Nur Anfangsstärken | 18 | 28 | 0 |
| Nur Übertragung | 0 | 32 | 0 |
| Nur Dauer | 44 | 44 | 0 |
| Gemeinsam | 81 | 102 | 0 |
| Zufällige Quellwahl, Vorzeichen und Zeitpunkt erhalten | 30 | 84 | 0 |
| Erregende Kontakte gesperrt | 0 | 82 | 0 |
| Hemmende Kontakte gesperrt | 8 | 89 | 0 |
| Grundströme gelöscht | 52 | 93 | 0 |
| Schreiben im Test gesperrt | 81 | 102 | 0 |
| Hemmende Quellen vertauscht, Mittel von vier | 16,5 | 86,25 | 0 |

Die gemeinsam gewählte Einstellung erreicht pro Graph im Mittel
0,48683 Wahrscheinlichkeit für die richtige Folge bei dem bereits
festgelegten Temperaturfaktor 0,09375. Gegen die vier Vertauschungen
gewinnt sie im Mittel 0,38490 und auf 18 Graphen. Damit ist das
Kriterium für die Rolle spezifischer hemmender Quellen erfüllt.
Die Vertauschungen können die Konkurrenz mit weiteren Ausgängen stören.

Bei 38 von 40 Modellen ist der mittlere Vorsprung der Zielfarbe vor der
anderen Farbe positiv. Der Median des schlechtesten Vorsprungs ist
−0,18186. Bei 36 von 160 Eingaben gewinnt der Punkt verfrüht.
81 richtige Folgen liegen nahe dem Erwartungswert von 80 für ein
System, das an dieser Stelle zufällig eine Farbe wählt und dann immer
den Punkt setzt. Die zuverlässige Unterscheidung beider Hinweise bleibt
offen. Die übrigen Messwerte und alle Kontrollen sind im Archiv enthalten.

## Reproduktion

[Auswahl](direct-local-mixing/screen), [Prüfung](direct-local-mixing/measure)
und [Training](direct-local-mixing/train) enthalten die Rohdaten und
pro Prozess gemessenen Ressourcen. Die 310 Prozesse verbrauchten
167,74 CPU-Sekunden. Höchster RSS 53.140 KiB in der Auswahl,
22.372 KiB beim Training. Der Prozess der Auswahl puffert auch
die Ausgabe für alle 320 Varianten.

~~~sh
cargo build --release --locked --example neural_signal --features checkpoint
python3 -B docs/benchmarks/tools/direct_local_mixing.py
python3 -B docs/benchmarks/tools/direct_local_mixing.py --collect /tmp/new-local-mixing
~~~
