# Wirkt die Satzgeschichte über Quellenwahl oder Gewichte?

[Die Trennung der Zustände](direct-local-boundary.md) zeigt geänderte
Quellen und geänderte Antworten. Ein gekreuzter Eingriff soll zeigen,
wie viel von der Wirkung die Auswahl der Kontakte vermittelt.

## Gekreuzte Ausbildung

20 neue Grundgraphen 16092 bis 16111 mit beiden Farbzuordnungen.
Gleiche Zellwerte, Pausen und sonstige Bedingungen wie im Grenzversuch.
Wieder 1.024 Epochen mit vier Sätzen und zwölf lokalen Beobachtungen
je Epoche. Zwei Modelle wählen die Eingänge ihrer Ausgabezellen lokal.
F bezeichnet fortlaufende Aktivität über vier Sätze, R den Neustart
vor jedem Satz. Sie geben ausschließlich die entstehenden Kontakte
mit Ziel, Quelle und Geburtszeitpunkt an zwei weitere Modelle weiter.

| Modell | Wahl der Quellen | Gewichte und intrinsische Zellströme |
|---|---|---|
| FF | F | F |
| RR | R | R |
| FR | F | R |
| RF | R | F |

Die Empfänger bilden dieselben Kontakte wie die jeweilige Vorlage
mit Anfangsgewicht null. Sie entwickeln alle Langzeitparameter auf
ihren eigenen Aktivitäten. FF und FR verwenden exakt dieselben
Kontaktpositionen und Vorzeichen, ebenso RR und RF. Ein fünftes
und sechstes Modell wählen zu den Zeiten von FF je eine zufällige
freie Quelle desselben Vorzeichens am selben Ziel, bei Ausbildung mit
F oder R. Sie kontrollieren den Unterschied zwischen Quellidentität
und bloßer Verteilung der erregenden und hemmenden Kontakte.

## Entscheidung

Je 256 fortlaufende Aufgaben mit gemischten Pausen und zwei frei
erzeugten Wörtern. Wir zerlegen den Gewinn FF − RR in die mittleren
Effekte von Quellwahl und Parameteranpassung. Die Zuordnung beider
Effekte gilt nur für diese experimentelle Übernahme ganzer Entwicklungs-
verläufe der Kontakte.

* Quellenwirkung gleich ((FF − RF) + (FR − RR)) / 2.
* Parameterwirkung gleich ((FF − FR) + (RF − RR)) / 2.
* Wechselwirkung gleich (FF − RF) − (FR − RR).

Für einen relevanten Haupteffekt verlangen wir mindestens 512
zusätzliche korrekte Antworten von 10.240 und positive Unterschiede
auf mindestens 14 Grundgraphen. Dieselbe Regel gilt separat für die
Quellidentität gegen die vorzeichengleiche Zufallswahl bei gleichem
Verlauf. Ein starker Vorzeichenwechsel der einfachen Effekte würde
gegen eine isolierte Erklärung sprechen. Wir berichten auch frühe
Punkte, Kontaktverteilung und Treffer je Abstand. Diese Kontrollen
dienen der Ursachenprüfung. Im eingesetzten Modell entscheidet die
lokale Regel weiterhin selbst.
