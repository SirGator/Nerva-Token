# Lokale Quellwahl beim Lernen aus acht Büchern

Das direkte Netz erreicht auf vier weiteren Büchern **3,287090 Nats
pro Zieltoken**. Es übertrifft die feste Architektur um 0,034740 Nats.
Bei gleichem Entwicklungsverlauf und zufällig ausgewählten Quellzellen
gleicher Polarität schrumpft der Vorteil auf 0,009697 Nats. Nur der erste
Vergleich erreicht die [vorab gewählte Schwelle](direct-local-books-protocol.md)
von 0,02. Ein Viergramm hat einen um 0,469354 Nats geringeren Verlust
als das beste hier ausgewählte neuronale Netz.

## Was lokal entsteht

135 Eingabezellen und 135 Ausgabezellen behalten über das ganze Training
ihre Zuordnung. 256 innere Zellen verarbeiten die Signale samt Rückkopplung.
Von 32.000 Synapsen des Ausgangsgraphen bleiben bei der lokalen Entwicklung
21.200 erhalten. Der Eingriff entfernt alle 10.800 Verbindungen aus dem Kern
in die Ausgabe. Die übrigen Pfade und Zelltypen sind vorgegeben.

Die lokale Regel beobachtet, wie die übertragene Aktivität einer inneren
Zelle mit der Differenz zwischen der späteren Rezeptorantwort und der
freien Antwort einer Ausgabezelle variiert. Der Empfänger kann in jedem
der ersten 80 Fenster eine passende Quelle aufnehmen. Die Orientierung
des Zusammenhangs muss zur Polarität der Quelle passen. Das unmittelbar
folgende Token liefert also schon in dieser Phase ein Lernsignal.
Am Ende hat jeder der acht Graphen 10.691 neue Kontakte. Je Empfänger
entstehen 46 bis 80, je Netz 932 bis 1.053 hemmende Kontakte. Das
anschließende gemeinsame Training darf die Gewichte und Grundströme
anpassen.

## Auswahl auf drei Büchern

Jeweils 16.384 Blöcke mit 23 Tokens aus acht Büchern, ein Durchgang,
352 Ziele je Fenster, Mischfolge 94100. Ein Block beginnt in Ruhe und
läuft intern mit vier Schritten pro Token durch. Die Auswahl auf 16410
bis 16412 nutzt die mittlere NLL nach 1.024 Fenstern auf pg12, pg45 und
pg36. Unter den beiden lokalen Varianten gewinnt die Übernahme der
Struktur mit auf null gesetzten neuen Gewichten und Grundströmen.

| Übergabe | Nach 80 | Nach 256 | Nach 512 | Nach 1.024 |
|---|---:|---:|---:|---:|
| Lokal mit Gewichten | 4,510369 | 3,487062 | 3,347027 | 3,254390 |
| Zufall mit Gewichten | 4,657499 | 3,506390 | 3,372231 | 3,266822 |
| Lokale Struktur | 4,905671 | 3,468722 | 3,344467 | **3,249142** |
| Zufallsstruktur | 4,905671 | 3,503281 | 3,371835 | 3,263761 |
| Feste Ausgangsstruktur | 3,726006 | 3,488693 | 3,371835 | 3,286116 |

Die beiden zurückgesetzten Varianten starten die gemeinsame Phase mit
Gleichverteilung. Die in Float32 über 5.632 Ziele akkumulierte NLL
liegt hier um rund 0,000396 über dem analytischen Wert ln(135).

## Prüfung auf vier anderen Büchern

Fünf neue Initialisierungen 16413 bis 16417 mit identischen Prüfblöcken.
Jedes Netz sagt 45.056 Folgetokens bei gegebenem Präfix voraus. Die
Häufigkeitsmodelle verwenden dieselben Trainingsblöcke und werden einmal
ausgewertet. Die Spalte ohne Schreiben schaltet die Neubildung schneller
synaptischer Spuren während der Prüfung aus.

| Modell | NLL | NLL ohne Schreiben | Top 1 | Trainingszeit je Netz |
|---|---:|---:|---:|---:|
| Lokale Struktur | 3,287090 | 3,287053 | 19,23 % | 57,86 s |
| Zufallsstruktur | 3,296787 | 3,296754 | 19,20 % | 77,95 s |
| Feste Ausgangsstruktur | 3,321830 | 3,321788 | 18,06 % | 40,46 s |
| Trigramm | 2,938274 | – | 25,53 % | – |
| Viergramm | 2,817736 | – | 30,62 % | – |

| Mittlerer NLL-Vorteil der lokalen Struktur | pg135 | pg205 | pg2376 | pg2680 | Positive Graphen |
|---|---:|---:|---:|---:|---:|
| Gegen Zufallsstruktur | 0,003268 | 0,016855 | 0,009204 | 0,009461 | 5/5 |
| Gegen feste Ausgangsstruktur | 0,039639 | 0,037512 | 0,030632 | 0,031179 | 5/5 |

43.316 von 225.280 Vorhersagen sind bei lokaler Struktur korrekt,
43.251 bei Zufallsstruktur und 40.679 bei fester Ausgangsstruktur.
Die fünf Graphen verarbeiten dieselben Texte. Die 225.280 Beobachtungen
entsprechen daher 45.056 verschiedenen Zielpositionen.

## Grenzen und Kosten

Der Vergleich mit der festen Architektur verändert zugleich die
Initialisierung, die Verteilung der Kontakte und das Training in den
ersten 80 Fenstern. Die Zufallskontrolle behält Empfänger, Zeitpunkt und
Polarität der neuen Synapsen bei. Die [Aufteilung nach Polarität](direct-local-polarity-books-protocol.md)
untersucht diese Unterschiede weiter. Der Verlust ändert sich beim
Abschalten der Spuren um weniger als 0,00005 Nats. Für längere
Abhängigkeiten und frei erzeugte Texte bleibt die Wirkung offen.

Alle Netze sehen 360.448 Ziele. Die lokale Entwicklung verarbeitet
28.160 davon und benötigt 117.760 neuronale Schritte, da auch das letzte
Token als Reiz eintrifft. Danach folgen 944 gemeinsame Updates mit
1.329.152 Schritten. Die feste Referenz hat 1.024 gemeinsame Updates
mit 1.441.792 Schritten. Die Zufallskontrolle berechnet zusätzlich die
Vorzeichenvorlage mit 117.760 Schritten. Die Zeiten enthalten diesen
Aufwand. Lokale Entwicklung auf CPU, gemeinsames Training auf CUDA.
Die 15 Auswahlprozesse liefen zusammen 1.074,94 s und die 15 Prüfprozesse
947,51 s einschließlich Auswertung und Export. Größte Prozess-RSS
305.084 KiB, größter beobachteter GPU-Prozessspeicher 234 MiB bei
500 ms Abtastung. Kurze Spitzen sind möglich.

## Reproduktion

Die erste Zeile prüft die archivierten [Auswahlmessungen](direct-local-books/selection)
und [Prüfmessungen](direct-local-books/confirmation) ohne GPU oder Bücher.
Die übrigen Zeilen wiederholen das Training mit den im
[Bücherprotokoll](direct-library-protocol.md) und in der
[Prüfliste](direct-local-books.sha256) festgelegten Rohdaten. Die
Prüfung übernimmt das ausführbare Programm der Auswahl.

~~~sh
python3 -B docs/benchmarks/tools/direct_local_books.py
d=$(mktemp -d)
python3 -B docs/benchmarks/tools/direct_local_books.py --export-dir "$d/selection"
python3 -B docs/benchmarks/tools/direct_local_books.py --confirm "$d/selection" --export-dir "$d/confirmation"
~~~
