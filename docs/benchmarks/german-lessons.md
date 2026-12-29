# Die Reihenfolge verändert die Fehler beim Lesen von Jahreszahlen

**Zwei Treffer bei 104 Fragen** nach gestuftem Training, **einer**
nach gemischtem Training. In keinem der 20 Absätze mit verschiedenen
Zieljahren beantwortet einer der Graphen zwei Fragen mit verschiedenen
korrekten Jahren. Beide Bedingungen des [Versuchsplans](german-lessons-protocol.md)
verfehlt. Die 95 unabhängigen Testfragen bleiben für NERVA reserviert.

## Freie Antworten auf die unveränderten Entwicklungsfragen

| Trainingsplan | Vier Ziffern und Stopp | 1000 bis 2099 | Im Absatz | Exakt | Exakt bei nur einem Jahr | Verschiedene gültige Jahre |
|---|---:|---:|---:|---:|---:|---:|
| [Gemischt](german-years/lessons-mixed-dev.json.gz) |104|93|3|1|0/11|23|
| [Gestuft](german-years/lessons-staged-dev.json.gz) |104|102|8|2|1/11|27|

Bei gleichmäßiger zufälliger Neuzuordnung der realen Antworten
zu den 104 Fragen wären im Mittel 1,77 bzw. 4,90 Fundstellen und
0,50 bzw. 0,99 exakte Treffer zu erwarten. Alle Ausgaben bleiben
dabei im Nenner. Das ist eine Kontrolle für die Häufigkeit der
erzeugten Zahlen. Allein die erste Jahresangabe im Absatz wäre
47-mal richtig. Der Abstand zu dieser einfachen Kontrolle ist groß.

In beiden Läufen verändert sich die Ausgabe bei wechselnden Fragen
zu demselben Absatz in 8 von 20 Absätzen mit verschiedenen Zielen.
Der [Vorversuch ohne Kopierübungen](german-year-bias.md) liefert
17 von 20, ebenfalls ohne zwei verschiedene richtige Antworten zum
selben Absatz. Hier ändern sich auch Datenmenge und Initialisierung.

### Welcher Fehler verschwindet?

Erst nach der Hauptauswertung haben wir die Ziffernwiederholungen
gezählt. Alle 104 Antworten je Graph sind vierstellig. Beim
gemischten Training ist beispielsweise `1888` allein 35-mal die
Ausgabe. Beim gestuften Training entfallen 30 Antworten auf `2016`
und 27 auf `2014`.

| Folge innerhalb der vier Ziffern | Richtige Antworten | Gemischt | Gestuft |
|---|---:|---:|---:|
| Letzte zwei Ziffern gleich |11|93|1|
| Letzte drei Ziffern gleich |4|83|0|

Die Stufung beseitigt das häufige Wiederholen am Ende dieses
Laufs. Das Netz bevorzugt dafür wenige wiederkehrende Zahlen.
Wie stark die Reihenfolge der Zeichen im Absatz die Wahl beeinflusst,
prüft der [Zifferntausch](german-swap-protocol.md) gesondert.

## Entscheidungen bei vorgegebenem richtigem Präfix

Jede Position wird mit korrekten vorhergehenden Ziffern bewertet.
Der Mittelwert des negativen Logarithmus der Wahrscheinlichkeit
(NLL) berücksichtigt auch das Stoppzeichen. Kleine Werte sind gut.

| Plan | Ziffer 1 | 2 | 3 | 4 | Stopp | Summe von 520 | NLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Gemischt](german-years/lessons-mixed-teacher.json) |80|33|14|12|104|243|1,5352|
| [Gestuft](german-years/lessons-staged-teacher.json) |45|30|14|15|104|208|1,9508|

Allein der Unterschied bei Ziffer 1 entspricht der gesamten Differenz
von 35 Treffern. In den anderen drei Ziffern liegen beide zusammen
bei 59 von 312. Ohne die synaptischen Spuren am Ende der Frage
sinken die Gesamtsummen auf 230 und 204. Beim Zurücksetzen der
Zellaktivität bleiben 104 und 167 Treffer. Vollständiges Zurücksetzen
ergibt dieselben Summen. Daraus folgt keine Gleichheit der Zustände
oder der Wahrscheinlichkeitsverteilungen.

## Aufwand und Kontrolle

Beide Graphen verwenden das [gleiche Training](tools/german_year_lessons.py)
mit unterschiedlicher Reihenfolge der 73.160 Präsentationen.
Jeder Lauf enthält 5.769.016 ungepolsterte Übergänge, 365.800
Zielentscheidungen und 4.576 Updates in drei Phasen. Am Ende haben
beide 1.220 Neuronen und 47.626 Synapsen. Der Startwert ist 16462.
Die Struktur wächst während der Entwicklung. Die Beispiele können
daher je nach Plan auf andere Phasen der Plastizität treffen.

| Plan | Training s | Max. RSS KiB | GPU-Stichprobe MiB | Freie Antworten s / max. RSS KiB |
|---|---:|---:|---:|---|
| [Gemischt](german-years/lessons-mixed.json) |696,21|545324|1898|6,98 / 294556|
| [Gestuft](german-years/lessons-staged.json) |680,18|479956|1962|7,02 / 295496|

Beide verarbeiten bei der freien Generierung 91.322 Eingabe- und
520 Ausgabetokens. Weitere GPU-Tests liefen teils gleichzeitig.
Zeit und Speichernutzung dienen der Dokumentation des Aufwands.
Aus einem gemeinsamen Startwert ist keine zuverlässige Rangfolge
der Trainingspläne ableitbar.

Die Rohantworten wurden lokal erneut gegen die unveränderte
[GermanQuAD-Aufteilung](german-years-protocol.md) ausgewertet.
Die archivierten Bewertungen stimmen vollständig überein. Das
Kommando `replay` prüft mit den privaten Dateien zusätzlich die
Neuzuordnung und die Wiederholungen. Die folgenden Prüfungen
benötigen nur die öffentlichen Daten.

~~~sh
tools=docs/benchmarks/tools
for order in mixed staged
do
  f=docs/benchmarks/german-years/lessons-$order
  python3 -B "$tools/german_year_lessons.py" "$f.json"
  python3 -B "$tools/german_years.py" "$f-dev.json.gz"
  python3 -B "$tools/german_year_teacher.py" "$f-teacher.json"
done
~~~
