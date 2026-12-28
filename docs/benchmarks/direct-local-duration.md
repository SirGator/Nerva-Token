# Mehr Rechenschritte unterdrücken den Transfer auf ungeübte Paare

**211 von 320 freien Starts und kein einziger richtiger Start ab
ungeübtem Paar** bei vier Schritten. Bei drei Schritten im selben
Profil gelingen 284 von 320 Starts ab Paar und kein freier Start.
Alle Versuche verwenden die 21 festen Eingänge und 21 festen
Ausgänge im [System für kurze Sätze](direct-local-stories.md).

Unter den 18 längeren Bedingungen der [Vorauswahl](direct-local-duration-protocol.md)
gewinnen vier Schritte, rotierende Mischung, Verstärkung 3/1/17/1,
steile Freisetzung und Lernen mit dem freigesetzten Quellsignal.
Auf den sechs Entwicklungsgraphen ergeben sich 60 von 96 Starts
ab Tier und 70 von 96 ab **geübtem** Wortpaar. Bei drei Schritten
waren es 0 und 95. Das Halten des ersten Reizes hilft dem Start,
die Beschränkung auf geübte Paare verdeckt eine Schwäche.

## Prüfung auf 20 neuen Graphen und zwei Verbzuordnungen

Sämtliche vorgegebenen Tier-Modalverb-Paare sind im Training
ausgespart. Für freie Starts gilt jedes der vier Modalverben,
danach sind passendes Tierverb und Punkt erforderlich. Jedes Wort
wirkt beim Lernen und bei der Verwendung gleich viele Schritte.
Die ersten vier Zeilen unterscheiden sich nur in dieser Dauer.

| Schritte | Start ab Tier / 320 | Start ab Paar / 320 | Strom ab Tier / 10.240 | Strom ab Paar / 10.240 | Gemischt / 10.240 |
|---|---:|---:|---:|---:|---:|
| 3 | 0 | 284 | 9.961 | 9.254 | 9.588 |
| 4 | 211 | 0 | 7.193 | 0 | 3.601 |
| 5 | 169 | 0 | 5.474 | 0 | 2.736 |
| 6 | 115 | 0 | 3.499 | 0 | 1.754 |
| 3, gleichmäßig und 24 | 3 | 232 | 9.105 | 10.093 | 9.882 |
| 3, gleichmäßig und Mischung | 140 | 288 | 7.822 | 10.090 | 9.192 |

Mit vier Schritten scheitern alle 10.240 vorgegebenen Fortsetzungen
bereits am Tierverb, davon 1.446 durch einen zu frühen Punkt.
Die kleinste der vier Quoten bleibt null. Der Mittelwert fällt auf
allen 20 Graphen, insgesamt um 35,05 Prozentpunkte. Keine Einstellung
erreicht die geforderten 95 % in jeder Aufgabe. Die Messung vermischt
eine Änderung der Lerndynamik und eine Änderung der Verwendung.
Sie erlaubt allein keine Aussage, wann die Information über das Tier
verschwindet oder ob sie sich noch auf die Ausgänge auswirkt.

## Eingriffe bei vier Schritten

In den beiden getrennten Strömen zusammen gelingen 7.193 von 20.480
Folgen. Mit gleich vielen zufälligen Quellen bei gleicher Polarität
und gleichem Zeitpunkt oder nach Sperren der neu entstandenen
erregenden Kontakte gelingen null. Bei Sperre der neuen hemmenden
Kontakte sind es 6.444. Gegenüber vier Vertauschungen der I-Quellen
beträgt der Gewinn im Mittel 636,25 mit 14 positiven Grundgraphen.
Ohne neue schnelle Spuren im laufenden Betrieb sind es 7.183.
Diese zehn zusätzlichen Treffer stammen von einem einzigen Graphen.

## Reproduktion

[Archiv](direct-local-duration) mit Zuordnungen, Wortströmen, Zeiten
und Verbindungen. Je Graph und Wörterbuch 24.576 Trainingswörter,
also 73.728 bis 147.456 Ticks. Arbeitskosten einschließlich Prüfungen
und Kontrollen in der Vorauswahl 288 Prozesse mit 1.137,687 CPU-s,
maximal 20.516 KiB RSS je Prozess. Bestätigung 240 Prozesse mit
1.138,425 CPU-s und maximal 22.196 KiB.

~~~sh
cargo build --locked --release --example neural_signal --features checkpoint
python3 -B docs/benchmarks/tools/direct_local_duration.py
python3 -B docs/benchmarks/tools/direct_local_duration.py --collect /tmp/new-duration --jobs 7
~~~
