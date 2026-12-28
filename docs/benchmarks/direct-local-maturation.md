# Wann aus lokalen Signalen unterschiedliche Verbindungen entstehen

Alle **20 von 20 Netzen** treffen unter beiden Zuordnungen alle vier
Farbentscheidungen einschließlich der frei erzeugten Folge bis zum
Punkt. Bei gleichen Daten und häufigerem Wachstum lösen 15 beide
Zuordnungen. Die zufällige Auswahl erreicht auf keinem Graphen beide.
Die Aufgabe ist ein Lernen bekannter nichtadditiver Kombinationen mit
vertauschten Bedeutungen. Sie prüft keine unbekannten Kombinationen.

## Gleiche Daten und Kontaktplätze

[Vorab festgelegt](direct-local-maturation-protocol.md) auf den
Graphen 15822 bis 15841. Direkte Ports, 246 mögliche innere Quellen,
je 16 freie Plätze an jedem der fünf zunächst abgetrennten Ausgänge.
Die [lokale Regel](direct-local-release.md) arbeitet mit der
übertragenen Aktivität u. Die Kontaktwahl richtet sich nach der
Kovarianz von u mit der Abweichung zwischen dem späteren Reiz des
gepaarten Eingangs und der aktuellen Antwort des Empfängers. Alle
bisherigen Verbindungen der inneren Schaltung bleiben unverändert.

Nur der Abstand der Gelegenheiten für neue Kontakte ändert sich.
Vorhandene Kontakte und zelleigene Grundströme werden nach jedem
Durchgang über zwölf Übergänge angepasst. Jede Lernkopie erhält 1.024
Durchgänge. Die Formationszeitpunkte sind vorgegeben. Die Wahl der
Quellen, ihr Vorzeichen aus dem Zelltyp und die entstehenden Stärken
ergeben sich im Graphen. Abfragen während des Trainings verwenden
separate Kopien.

| Abstand | Vollständig nach 256 / 20 | Nach 512 / 20 | Nach 1.024 / 20 | Richtige Folgen am Ende / 160 | Beträge null / 80 |
|---:|---:|---:|---:|---:|---:|
| 4 | 9 | 14 | 15 | 150 | 12,85 |
| 16 | 13 | 17 | 19 | 159 | 3,425 |
| **32** | 9 | 17 | **20** | **160** | 1,1 |
| 48 | 5 | 15 | 19 | 159 | 0,475 |

Bei Abstand 32 sind nach 256 Durchgängen erst 40 Kontakte vorhanden.
Am Ende sind in allen Varianten 80 Plätze belegt. Die mittlere Zahl
gemeinsamer aktiver Quellen der beiden Farbzellen ist bei Abstand 32
sogar etwas größer als bei vier (2,75 gegenüber 2,30). Bei 32 bleiben
wesentlich weniger neu gebildete Verbindungen ohne Wirkung. Welche
dieser Unterschiede den Erfolg erklärt, ist offen.

## Eingriffe im Hauptvergleich

| Variante | Richtige Folgen / 160 | Vollständige Graphen / 20 | Mittlere Wahrscheinlichkeit |
|---|---:|---:|---:|
| Lokal, Abstand 32 | 160 | 20 | 0,97638 |
| Zufällige Quellwahl, gleiche Vorzeichen und Zeitpunkte | 51 | 0 | 0,33139 |
| Erregende Kontakte gesperrt | 0 | 0 | 0,000004 |
| Hemmende Kontakte gesperrt | 129 | 6 | 0,79300 |
| Hemmende Quellen vertauscht, Mittel von vier | 48 | 0,5 | 0,29257 |
| Gelernte Grundströme gelöscht | 126 | 6 | 0,78094 |
| Schreiben im Test gesperrt | 160 | 20 | 0,97632 |

Alle vorab festgelegten Kriterien sind erreicht. Fünf zusätzliche
vollständig richtige Graphen und zehn richtige Folgen mehr als bei vier.
Die Wahrscheinlichkeit beider Folgewörter gewinnt gegenüber dem Mittel
der vier Vertauschungen 0,68381 und steigt auf allen 20 Graphen.
Der Temperaturfaktor 0,09375 beeinflusst die Wahrscheinlichkeit.
Die Entscheidungen selbst beruhen auf dem eindeutigen Maximum unter
allen fünf Ausgängen. Der Eingriff an den I-Quellen erhält deren
Gewichte und Empfänger. Ein vollständiges Sperren ist weniger schädlich
als die Umleitung von Hemmung auf andere Quellen.

Der Befund verlangt weder eine neue Aktivierungsfunktion noch
eine trainierbare Matrix außerhalb der Schaltung. In diesem kurzen
Versuch ist auch das Schreiben synaptischer Kurzzeitspuren im Test für
die vollständigen Entscheidungen entbehrlich. Der Befund überträgt
sich nicht automatisch auf lange Kontexte oder Bilder.

## Reproduktion

[Protokolle der 160 Prozesse](direct-local-maturation), zusammen
731,34 CPU-Sekunden, höchstens 19.924 KiB RSS je Prozess. Die Spalte
detail enthält zu den Messzeitpunkten die fünf Listen von Quellen mit
Beträgen in Entstehungsreihenfolge. Für Vertauschungen enthält sie
die Umsortierung der I-Quellen. Der Prüfer rekonstruiert die Abfolge,
prüft Vorzeichen, Zahl und Beträge und vergleicht die Endentscheidungen
mit einer zweiten Auswertung derselben Graphen.

~~~sh
cargo build --release --locked --example neural_signal --features checkpoint
python3 -B docs/benchmarks/tools/direct_local_maturation.py
python3 -B docs/benchmarks/tools/direct_local_maturation.py --collect /tmp/new-local-maturation
~~~
