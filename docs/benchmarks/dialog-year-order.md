# Die kurze Kopieraufgabe zuerst zu üben schadet hier dem späteren Abruf

Bei einem [festgelegten Budget](dialog-year-copy-protocol.md) bewältigt der
von Anfang an gemischt trainierte Graph **164 von 220** neuen Jahren
mit nachfolgender Frage. Beginnt das Training mit kurzen Formen, sind
es **116**. Das Kriterium für `short` ist verfehlt. Der Versuch mit
umgekehrter Reihenfolge erzielt auf den beiden kürzesten Aufgaben
die höchsten Werte. Bei verändertem Wortlaut und zusätzlichem Abstand
fällt er deutlich zurück.

| Aufgabe, je 220 unbekannte Jahre | Gemischt | Zuerst kurz | Zuerst verzögert |
|---|---:|---:|---:|
| Zahl am Schluss |206|181|212|
| Punkt |193|168|209|
| Nachfolgender Satz |175|136|154|
| Nachfolgende Frage |164|116|159|
| Umformulierter Anfang |66|27|19|
| Zwei zusätzliche Sätze |25|20|4|

Alle 3.960 Antworten auf unbekannte Zahlen enden selbstständig.
Jede Spalte prüft die gleichen 220 Zahlen in sechs Formen. Die
letzten beiden wurden nie trainiert. Auf den vier bekannten Formen
mit bekannten Kontrollzahlen ergeben sich 212, 210, 186 und 186
Treffer beim Mischen, 195, 191, 124 und 118 bei `short` sowie
217, 215, 172 und 180 bei `delayed`.

## Dieselben Fragen im direkten Vergleich

Beim Wechsel von gemischt zu zuerst kurz werden nach der Frage
23 zuvor falsche Antworten richtig, aber auch 71 richtige Antworten
falsch. In der umgekehrten Trainingsreihenfolge sind es 38 neu
richtige und 43 neu falsche. Der kleine Unterschied von fünf
Antworten im Gesamtwert zwischen `mixed` und `delayed` verdeckt
also 81 geänderte Bewertungen.

| Frage nach dem Jahr | Erste Ziffer | Zweite | Dritte | Vierte | Gültige Jahre |
|---|---:|---:|---:|---:|---:|
|Gemischt|220|204|183|173|220|
|Zuerst kurz|218|199|139|133|219|
|Zuerst verzögert|220|205|177|173|220|

Die Ziffernwerte beurteilen jede Stelle der frei erzeugten Antwort.
Die Stellen können gemeinsam scheitern. Die Epochen 25 bis 48
verwenden in allen Varianten sämtliche Beispiele. Die ersten
24 Epochen bestimmen, welche Aufgaben im Entwicklungs- und
Stabilisierungsabschnitt vorkommen und ob sie schon innerhalb
einer Epoche wiederholt werden. Dieser eine Start trennt diese
beiden Einflüsse nicht.

## Kontrolle und Aufwand

Das [frühere Ergebnis](dialog-year-copy.md) ist durch den neu
gebauten Trainingslauf mit gemischter Reihenfolge bytegenau
reproduzierbar. Die 2.200 generierten Datensätze inklusive IDs und
Stoppgrund sind ebenfalls paarweise identisch. Der SHA-256-Wert des
Exports ist `6c93961c016a533fcf3b3e4816d2799a494f3625fe558a42915161ba83b52647`.

Jeder Lauf hat 5.280 Updates, 3.886.080 Übergänge und 844.800
gewichtete Zielübergänge. Jeder Graph wächst auf 800 Zellen und
29.770 Verbindungen. Speicher ist maximaler Prozess-RSS in KiB
bzw. periodisch gemessener GPU-Prozessspeicher beim Training.

| Messdaten | Letztes Verlustfenster | Training s / RSS | GPU MiB | Generierung s / RSS |
|---|---:|---|---:|---|
|[Gemischt](dialog-year-copy/order-mixed-16461.json.gz)|0,06724|287,22 / 319368|234|3,84 / 287176|
|[Zuerst kurz](dialog-year-copy/order-short-16461.json.gz)|0,17720|285,72 / 316696|234|3,79 / 287112|
|[Zuerst verzögert](dialog-year-copy/order-delayed-16461.json.gz)|0,09680|287,70 / 320324|266|3,78 / 285160|

~~~sh
for plan in mixed short delayed
do
  python3 -B docs/benchmarks/tools/dialog_year_copy.py \
    "docs/benchmarks/dialog-year-copy/order-$plan-16461.json.gz"
done
~~~

Der [Versuch mit ganzen Artikeln](german-lessons-protocol.md)
prüft zusätzlich den Übergang von kurzen Formen auf echte Fragen.
Die reine Kopieraufgabe verlangt keine Entscheidung zwischen
verschiedenen Jahreszahlen eines Textes.

Der [Folgeversuch](dialog-year-slow.md) hält den gemischten Plan fest
und trainiert zusätzlich die drei Parameter eines langsamen Zellzustands.
