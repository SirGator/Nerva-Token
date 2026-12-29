# Beim gemeinsamen Lernen kann die direkte Ausgabe fehlende I-Kontakte ausgleichen

Werden alle 7.822 lokal gewählten I-Kontakte zu den Ausgaben vor
dem gemeinsamen Training entfernt, steigt die mittlere NLL auf
vier Büchern um **0,000716 Nats**. Werden sie durch gleich viele
zusätzliche E-Kontakte ersetzt, sinkt sie um 0,000390. Beide
Varianten erfüllen die [vorab festgelegte Kompensationsregel](direct-local-retrain-protocol.md).
Das gilt für diese tanh-Graphen und dieses Lernbudget. Die
hemmenden Verbindungen innerhalb des Kerns bleiben aktiv.

## Training auf derselben lokalen Vorgeschichte

Wir verwenden die acht [Bildungsgeschichten](direct-local-polarity-books.md)
16418 bis 16425 bis Fenster 80. Die 85.528 Ausgangskontakte
umfassen 77.706 E und 7.822 I. Die Eingriffe erfolgen je
Empfänger. Alle Ausgangskontakte starten vor dem gemeinsamen
Lernen mit Gewicht null. Bei E-Ersatz stammen die neuen Kontakte
von zufällig gewählten, bisher unverbundenen E-Quellen.
Eine Kontrolle entfernt je Empfänger dieselbe Anzahl E-Kontakte
wie bei der Entfernung der I-Kontakte. Die übrigen 21.200 Kanten
jedes Graphen starten in allen Varianten identisch.

Auf die lokale Entwicklung mit 28.160 Zielen folgen 944 gemeinsame
Fenster mit 332.288 Zielen. Die Verläufe auf den Validierungsbüchern
sowie die Abschlussergebnisse auf allen 360.448 Prüfentscheidungen
über acht Graphen ergeben folgende Mittelwerte.

| Projektion | NLL bei 256 | 512 | 1.024 | Prüfung | Top 1 | Ohne Schreiben in der Prüfung |
|---|---:|---:|---:|---:|---:|---:|
| Unverändert | 3,46960 | 3,34740 | 3,24878 | 3,28548 | 18,284 % | 3,28539 |
| I entfernt | 3,47279 | 3,34507 | 3,24919 | 3,28619 | 18,324 % | 3,28610 |
| I durch E ersetzt | 3,47141 | 3,34438 | 3,24754 | 3,28509 | 18,283 % | 3,28500 |
| Gleich viele E entfernt | 3,47442 | 3,35069 | 3,25290 | 3,28941 | 18,256 % | 3,28933 |

Die Abstände beider Varianten ohne I-Projektion liegen auf jeweils
sieben der acht Graphen und allen vier Büchern unter 0,005 Nats.
Bei beiden liegt der Rückgang von Top 1 unter 0,25 Prozentpunkten.
Gegenüber dem Entfernen gleich vieler E-Kontakte ist das Entfernen
der I-Kontakte um 0,00321 Nats günstiger. Keiner dieser drei
Unterschiede erreicht die Grenze für einen Vor- oder Nachteil
von 0,005 Nats. Das Lernverfahren erreicht weiterhin nur rund
18 % richtige Vorhersagen. Eine Aussage zur Gleichwertigkeit
bei allgemein guter Sprachqualität wäre verfrüht.

## Ergänzende Diagnose auf denselben Stellen wie die akute Sperre

Auf jedem vierten Prüfblock ab Index null messen wir die
[Ströme unmittelbar vor der Ausgabe](direct-local-current.md)
nach dem erneuten Training. Alle vier Zeilen betreffen dieselben
90.112 Ziele. Der letzte Schritt wird jeweils gesondert berechnet.
Die vollständige Rekonstruktion hat auch hier maximalen Logitfehler
null. Der Betrag E− summiert die Beträge der negativen E-Ströme
pro Ziel über alle Ausgangszellen.

| Ausbildung | NLL | E− Betrag | Negativer Anteil an E | Mehrverlust beim Entfernen von E− im letzten Schritt | Mehrverlust I-Sperre im Block |
|---|---:|---:|---:|---:|---:|
| Unverändert | 3,270921 | 6,5344 | 52,43 % | 0,07068 | 0,02877 |
| I entfernt | 3,270932 | 6,9735 | 53,80 % | 0,08292 | 0 |
| I durch E ersetzt | 3,270199 | 7,2542 | 53,67 % | 0,07883 | 0 |
| Gleich viele E entfernt | 3,274854 | 6,1014 | 52,31 % | 0,07339 | 0,03130 |

Beim späteren Sperren der I-Projektion des unveränderten Modells
steigt die NLL hier auf 3,299694. Ohne I-Projektion während des
gemeinsamen Trainings liegt der Verlust nur **0,0000115 Nats**
über dem intakten Vergleich. Der gestiegene Betrag der negativen
E-Ströme und ihre Wirkung beim Abschalten passen zu einer teilweisen
Kompensation durch negative Zellaktivität. Die übrigen trainierten
Parameter können sich ebenfalls anpassen. Aus dieser Diagnose
folgt keine eindeutige Aufteilung der Kompensation.

## Reproduktion

~~~sh
python3 -B docs/benchmarks/tools/direct_local_retrain.py
python3 -B docs/benchmarks/tools/direct_local_retrain_current.py
python3 -B docs/benchmarks/tools/direct_local_retrain.py --export-dir NEU --books BUECHER
python3 -B docs/benchmarks/tools/direct_local_retrain_current.py --export-dir STROM --models NEU --books BUECHER --jobs 6
~~~

Die ersten beiden Zeilen prüfen die [Archive](direct-local-retrain/).
Die dritte wiederholt die Referenz 16418 und die 24 Eingriffe,
die vierte die ergänzende Strommessung. Die übrigen Referenzen
stammen aus der früheren Reihe. Der Referenzlauf reproduzierte
die Datei mit gleicher SHA-256-Prüfsumme und sämtliche NLL- und
Trefferwerte. Eine erste Ausführung stoppte nach genau dieser
Kontrolle wegen des Vergleichs einer ganzzahligen Dateigröße mit
ihrer Textdarstellung. Die [aufgezeichnete Wiederholung](direct-local-retrain/pilot.tsv)
ist ebenfalls identisch und wurde nach Korrektur des Prüfprogramms
separat nachgeprüft.

Die 25 GPU-Prozesse der vollständigen Reihe liefen zusammen
1.007,09 s, maximaler RSS 292.620 KiB und höchste beobachtete
GPU-Belegung 234 MiB bei 500 ms Abtastung. Der abgebrochene
Kontrolllauf beanspruchte zusätzlich 47,64 s, 289.672 KiB und
234 MiB. Die 25 neuen CPU-Messungen der Ströme benötigten in
Summe 457,13 s Prozesslaufzeit und 453,70 s CPU-Zeit, maximal
54.372 KiB pro Prozess.

Die [Folgeprüfung mit positiver Übertragung](direct-local-cutoff.md)
schließt die Umkehr der Stromrichtung aus und wiederholt sowohl das
gemeinsame Lernen als auch die akute Sperre.
