# Zwei Hinweise mit einer Pause

**Nach vier stillen Schritten steigt die Zahl richtiger Antworten von
5.166 auf 8.724 von 10.240. Ohne Pause fällt sie von 10.240 auf 7.633.**
Das [vorab gesetzte Ziel](direct-local-delay-protocol.md) von 95 %
in beiden Fällen wird verfehlt. Wir behalten deshalb die bisherige
Einstellung für den [direkten Wortbetrieb](direct-local-live.md).

## Was verändert wurde

Vor tanh wirken die vorigen Aktivitäten einer Zelle mit einem eigenen
Faktor nach. Wir variieren diesen vorhandenen Parameter einheitlich je
Region und lassen alle Ausgangszellen bei 0,30. Gleiche 246 innere
Zellen und je fünf direkte Eingabe- und Ausgabeneuronen. Auf den sechs
Entwicklungsgraphen 15980 bis 15985 mit beiden Zuordnungen hat unter 30
Kombinationen die Einstellung 0,60 am Eingang und 0,50 im Inneren mit
wechselnden Abständen die höchste Mindesttrefferzahl. Die 64 Aufgaben
pro Zuordnung und Graph ergeben ohne Pause 648, bei einem Schritt 736,
bei zwei 768 und bei vier 610 von jeweils 768 vollständigen Antworten.

Eine Epoche enthält vier kurze Sätze mit Neustart vor jedem Satz,
zwölf Lerngelegenheiten und vier Ticks je Wort. Bei der Ausbildung mit
Pausen folgen die Abstände 0, 4, 1, 3 und 2 im Wechsel der Epochen
für **alle** Übergänge. Dieselbe Regel beobachtet die freigesetzte
Aktivität und die Ausgangszelle vor der Pause, anschließend das
Eingangsneuron beim nächsten Wort. Die zeitliche Paarung wird von
außen vorgegeben. Die 1.024 Epochen verarbeiten dieselben 16.384 Wörter
und benötigen 90.112 statt 65.536 Schritte, also 37,5 % mehr.

Im Test läuft der Graph ohne Neustart. Nur zwischen der Farbe und dem
folgenden Hinweis liegen zusätzliche Schritte ohne Eingabe. Die
[Schreibregel im Betrieb](direct-local-bounds.md) ist für alle Varianten
`signed`. Abstände und Eingriffe bekommen jeweils eine eigene Sitzung.

## Neue Graphen 15986 bis 16005

20 Grundgraphen mit je zwei gegenläufigen Zuordnungen. Die Reihenfolge
deckt alle aufeinanderfolgenden Paare der vier Aufgaben ab und wiederholt
sich nach 16 Eingaben aus je zwei Wörtern. Jede Zelle der Tabelle zählt
korrekte, frei erzeugte Zweierfolgen aus Farbe und Punkt von 10.240.
Die 8 und 16 Schritte langen Pausen lagen außerhalb der Auswahl.

| Ausbildung und Eingriff | 0 | 1 | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|---:|
| Unverändert | 10.240 | 8.796 | 5.696 | 5.166 | 5.120 | 5.120 |
| Nur wechselnde Abstände | 9.728 | 10.240 | 8.952 | 5.254 | 5.120 | 5.120 |
| Nur stärkere Rückwirkung | 9.712 | 10.051 | 9.622 | 7.345 | 5.248 | 4.992 |
| Beides | 7.633 | 9.650 | 10.000 | 8.724 | 5.248 | 5.056 |
| Beides, Spuren nach jedem Tick gelöscht | 7.723 | 9.681 | 10.000 | 8.657 | 5.248 | 5.056 |
| Beides, Zellaktivität und Zeitgeber nach der Farbe gelöscht | 5.056 | 5.056 | 5.056 | 5.056 | 5.056 | 5.056 |

Bei vier Schritten gewinnen alle 20 Graphen gegenüber der unveränderten
Ausbildung, sechs erfüllen in beiden Zuordnungen mindestens 244 von 256
Aufgaben. Bei zwei Schritten sind es 17. Mit Spuren gelingen bei vier
Schritten 67 Folgen mehr als nach regelmäßigem Löschen, nur zwei Graphen
gewinnen. Der geforderte Vorteil von 512 und 14 positiven Graphen bleibt
aus. Die Spuren allein tragen die Entscheidung unter diesem Eingriff
ebenfalls kaum. Das lässt die Möglichkeit anderer Lernbedingungen offen.

## Verschiedene Fehler

Ohne Pause setzt das ausgewählte Modell 2.064-mal vorzeitig einen Punkt,
293-mal die Gegenfarbe und 250-mal ein falsches Ende nach richtiger Farbe.
Nach vier stillen Schritten sind es 0, 1.382 und 134. Die Erklärung allein
durch Vergessen passt schlecht zum häufigen vorzeitigen Ende ohne Pause.
Ein möglicher Einfluss der unterschiedlichen Vorgeschichten beim Lernen
und beim Test bleibt zu prüfen.

Sperren der nachträglich gebildeten erregenden Verbindungen lassen
bei vier Schritten 563 richtige Antworten übrig, Sperren der hemmenden
7.405. Bei vier Vertauschungen der hemmenden Quellidentitäten sinkt die
mittlere Wahrscheinlichkeit der richtigen Zweierfolge um 22,53
Prozentpunkte, mit Gewinn für die ursprüngliche Zuordnung auf allen
20 Graphen. Ohne Pause beträgt der Vorteil 27,82 Punkte auf 19 Graphen.
Die Wahrscheinlichkeit bezieht das korrekte Ende unter vorgegebener
richtiger Farbe ein und verwendet den bisherigen Temperaturfaktor
0,09375. Der Hilfszweig beeinflusst keine freie Entscheidung.

## Reproduktion

[Ausgaben aller Schritte der Entscheidungen und Prozessmessungen](direct-local-delay)
liegen als verlustfrei komprimierte TSV-Dateien vor. Der Prüfer liest
sowohl die XZ-Archive als auch frische Gzip-Messungen. Die Vorauswahl
benötigte 1.176,64 CPU-Sekunden in 360 Prozessen und höchstens 22.712
KiB RSS pro Prozess. Die 160 Prüfprozesse benötigten 800,96 CPU-Sekunden
und höchstens 43.796 KiB RSS. Die Prozesse umfassen Training, Test
und Protokollierung. Alle Resultate gelten nur für die synthetische
Fünf-Token-Aufgabe.

~~~sh
cargo build --locked --release --example neural_signal --features checkpoint
python3 -B docs/benchmarks/tools/direct_local_delay.py
python3 -B docs/benchmarks/tools/direct_local_delay.py --collect /tmp/new-delay --jobs 6
~~~
