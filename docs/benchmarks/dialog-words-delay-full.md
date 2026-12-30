# Werden auch alle ungeübten Zwischenzeiten überbrückt?

**127 von 240 neuen Namen** bestehen alle 65 abgefragten Dauern in
`wide-r10`. Jeder dieser Namen erfordert 780 vollständige, frei erzeugte
Antworten. In jeder der drei Kontrollen sind es null. Der
[vorab festgelegte Vergleich](dialog-words-delay-full-protocol.md)
aus `38cd8b5` erfüllt das primäre und das sekundäre Kriterium. Das
Zuverlässigkeitsziel wird knapp verfehlt. Dies ist ein Ergebnis zur
Wirkung des ersten Namens über eine störungsfreie Pause.

## Wie sich das Ergebnis zusammensetzt

Für jeden der 20 Starts 16848–16867 werden 18 Namen trainiert und
zwölf andere aus denselben sechs Buchstaben geprüft. Das Netz soll auf
`AB?AB` mit `1.` und auf `AB?BA` mit `2.` antworten. Die Pause liegt vor
dem Fragezeichen. Jeder Name wird mit allen zwölf neuen Namen verglichen.
Eine falsche Entscheidung oder ein fehlender Punkt genügt, damit der
Name bei dieser Dauer scheitert. Jeder Vergleich beginnt mit einem
frischen Zustand, während der Aufgabe läuft der Graph durchgehend.

| Plan | 0 Takte | 8 | 22 | 32 | 64 | Alle 0–64 | Ganze Umkehrpaare /120 |
|---|---:|---:|---:|---:|---:|---:|---:|
| wide-r10 | 189 | 211 | 198 | 195 | 147 | 127 | 50 |
| wide-r8 | 5 | 8 | 8 | 5 | 16 | 0 | 0 |
| fixed-r10 | 0 | 0 | 101 | 0 | 0 | 0 | 0 |
| fixed-r8 | 0 | 0 | 99 | 0 | 0 | 0 | 0 |

Die [breite Übung](dialog-words-delay-range.md) verwendet zehn
verschiedene Dauern mit Mittelwert 22, die feste stets genau 22.
`r10` und `r8` starten den rekurrenten Koeffizienten der Zellregel
bei −10 und −8. Bei fester Dauer gelingt beiden ein Teil der
geübten Vergleiche. Bei wechselnden Abständen hat der Startwert
eine große Wirkung. Diese beiden Faktoren wirken im untersuchten
Bereich zusammen. Die Ursache dafür ist damit noch nicht lokalisiert.

`wide-r10` löst über alle zehn geübten Dauern 127 Namen und über
alle 55 ungeübten Dauern 134. Alle 127 der ersten Gruppe bestehen
auch die ungeübten Zeiten. Für jedes der 50 vollständigen Umkehrpaare
gelingt dies in beiden Orientierungen des ersten Namens.

## Auswertung pro Start

In aufsteigender Reihenfolge der Startwerte lauten die Anzahlen
durchgehend richtiger Namen von jeweils zwölf

~~~text
8 1 0 7 9 9 10 3 7 7 11 8 7 0 9 8 10 8 3 2
~~~

Gegen `wide-r8` und gegen `fixed-r10` liegen die Unterschiede bei
jeweils +127 Namen und 18 gewonnenen Starts. Die beiden anderen
Starts sind Gleichstände. Gefordert waren jeweils +48 und 12 Siege.
Von den geforderten 120 Namen und 16 Starts mit mindestens sechs
Namen werden 127 und 14 erreicht. Die Namen innerhalb desselben
Netzes sind keine unabhängigen Wiederholungen.

## Verlängerung und Eingriffe

| Zusätzlicher Prüfpunkt | An diesem Punkt /240 | Alle früher geprüften Punkte und dieser /240 |
|---|---:|---:|
| 64 | 147 | 127 |
| 65 | 144 | 124 |
| 72 | 120 | 102 |
| 80 | 85 | 70 |
| 96 | 46 | 36 |
| 128 | 13 | 10 |

Jenseits von 65 sind es Stichproben. Bei den 14 zuvor geprüften
Zeiten 0–8, 12, 16, 24, 32, 64 bleiben nach Löschen der kurzfristigen
synaptischen Spuren direkt vor dem Fragezeichen dieselben 127 Namen
durchgehend korrekt. Am Einzelpunkt 64 sinkt die Zahl von 147 auf
146. Löschen der Zellaktivität oder des gesamten Zustands ergibt
null über die 14 Zeiten. Eine Rolle der Synapsen im Training, beim
Schreiben oder für einzelne Ausgaben ist damit weiterhin möglich.

## Reproduktion und Ressourcen

80 Graphen mit je 54 Neuronen und 945 Synapsen. Pro Graph 2.448
Updates, 58.752 Beispiele, 117.504 Zielzeichen, 352.512
Ziel- und Eingabeübergänge, 117.504 zusätzliche Takte vor der
Antwort und 1.292.544 zwischen Probe und Frage. Höchster RSS je
Prozess 46.320 KiB. Training 2.461,48 CPU-s, Zwischenprüfungen
13,25 CPU-s, Einfrieren 0,74 CPU-s. Die 645.120 Prüfungen mit und
ohne Eingriffe und 806.400 Prüfungen im erweiterten Zeitraster
benötigen 111,68 und 252,96 CPU-s. Die Auswertung gleicht die
überlappenden Prüfungen pro Graph und Name ab.

~~~sh
cd docs/benchmarks
python3 -B tools/dialog_word_delay_full.py dialog-words/delay-full.json.gz
python3 -B -m unittest discover -s tools -p 'test_dialog_word_delay_full.py'
~~~

[Programm](tools/dialog_word_delay_full.py) · [Antworten und Aufwand](dialog-words/delay-full.json.gz)
