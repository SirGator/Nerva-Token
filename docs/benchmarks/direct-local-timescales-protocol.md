# Können unterschiedliche Nachwirkungen frühe und späte Antworten trennen?

Bei [gleichmäßig längerer Nachwirkung](direct-local-contrast.md)
kommt das Tierverb häufig vor dem Modalverb. Wir lassen jetzt die
vorhandenen Zellen des inneren Netzes unterschiedlich lange nachwirken.
Die lokale Regel wählt ihre Eingänge ohne Kenntnis der Faktoren.
Es gibt keine Zuweisung zu Wortarten oder zu bestimmten Funktionen.

## Vergleich

Rezeptoren und Ausgänge bleiben bei 0,30. Unter den inneren Zellen
werden die erregenden und hemmenden Zellen getrennt mit einem vom
Grundgraphen abhängigen Zufallsstrom gemischt. Bei Streuung bekommt
in jeder vollständigen Dreiergruppe eine Zelle den Faktor 0,90,
die beiden anderen 0. Die restlichen bleiben bei 0,30. In beiden
Polaritäten bleiben die Anzahl und der Mittelwert gleich. Das ist
keine Gleichheit der entstehenden Aktivität oder des Energiebedarfs.

20 neue Graphen 16292 bis 16311, je zwei Verbzuordnungen. Wir prüfen

* alle Zellen gleich,
* Streuung nur in erregenden Zellen,
* Streuung nur in hemmenden Zellen,
* Streuung in beiden Gruppen.

Alle vier bei drei und vier Rechenschritten, jeweils im gleichmäßig
verstärkten und im steil freisetzenden Profil des
[Dauerversuchs](direct-local-duration.md), immer mit mix2. Das ergibt
16 Bedingungen zu je 256 Epochen mit denselben Beispielen.
Die vier Aufgaben, Ausgaberegel und Kontrollen bleiben erhalten.
Beim Hauptprofil streuen wir die Faktoren zusätzlich nach dem Lernen
neu, bei gleichen Anzahlen je Polarität. Kein weiteres Lernen.

## Entscheidung

Primär vergleichen wir die Streuung in beiden Gruppen gegen gleiche
Zellen im steilen Profil mit vier Schritten. Mindestens zehn
Prozentpunkte Gewinn der kleinsten Quote, höheres Mittel auf 14 von
20 Grundgraphen und höchstens zwei Prozentpunkte Verlust pro Aufgabe.
Die Qualitätsschwelle bleibt 95 % in jeder Aufgabe. Für einen Beitrag
der erlernten Zuordnung von Nachwirkung und Verbindungen verlangen
wir im Mittel gegenüber vier neuen Verteilungen mindestens 512
zusätzliche korrekte Sätze in den beiden Strömen zusammen und
14 positive Grundgraphen. Dieselben Kriterien gelten für die
Vertauschung der hemmenden Kontaktquellen und die Zufallskontrolle.
Jede andere erfolgreiche Einstellung braucht eine unabhängige Prüfung.
