# Welche Quellwahl hilft dem Sprachmodell?

Beim lokalen Wachstum auf acht Büchern liefert die Wahl der
**erregenden Quellen** einen mittleren Vorteil von **0,015626 Nats**
pro Vorhersage. Der Vorteil der hemmenden Quellwahl liegt bei
0,001459 Nats. Nur der erste Beitrag erreicht die vorab festgelegten
0,005 Nats und ist auf allen acht Graphen und vier Testbüchern
positiv. Das ist ein Befund über die Partnerwahl vor dem gemeinsamen
Training. Die Wirkung einer Sperre bereits ausgebildeter Kontakte
bleibt eine andere Frage.

## Gleicher Anfang der gemeinsamen Phase

Auf den Graphen 16418 bis 16425 erzeugt die [lokale Regel](direct-local-books.md)
je 10.691 Kontakte aus dem Kern zu den 135 Ausgaben. Über acht Graphen
sind es 77.706 erregende und 7.822 hemmende. Die zufällige Zuordnung
gleicher Polarität pro Platz ändert davon 77.316 bzw. 7.675 Quellen.
Die beiden Eingriffe haben damit sehr verschiedene Größen. Der größere
Gesamteffekt bei E erlaubt keine Aussage über die einzelne Synapse.

Wir bilden jeden Plan einmal auf den ersten 28.160 Zielen und verwenden
ihn in vier Kombinationen. Alle neuen Beträge und Grundströme werden
vor dem gemeinsamen Training auf null gesetzt. Der anfängliche
Validierungswert und die Treffer sind pro Graph und Buch identisch
mit der spät gestarteten Kontrolle. Für die Gleichverteilung ergeben
sich 4,905671 Nats nach Summation in Float32 über 5.632 Positionen.

## Vorhersagen auf pg1497, pg3207, pg1232 und pg5827

Mittel über acht Graphen und vier weitere Bücher mit je 11.264 Zielen.
Die 135 Tokens besitzen eigene feste Rezeptor- und Ausgabezellen im
Graphen. Jedes Ergebnis betrifft gegebene Präfixe bis 22 Tokens.

| Quellwahl bzw. Kontrolle | NLL | Top 1 | NLL ohne neue Spuren | Gemeinsames Training je Netz |
|---|---:|---:|---:|---:|
| E und I lokal | 3,285477 | 18,28 % | 3,285392 | 37,80 s |
| Nur E lokal | 3,286880 | 18,23 % | 3,286798 | 37,80 s |
| Nur I lokal | 3,301047 | 18,26 % | 3,300953 | 37,63 s |
| Beide zufällig | 3,302562 | 18,16 % | 3,302474 | 37,78 s |
| Fester Graph, Nullstart ab Fenster 81 | 3,300092 | 18,21 % | 3,300003 | 37,10 s |
| Fester Graph, Nullstart ab Fenster 1 | 3,295400 | 18,21 % | 3,295301 | 40,20 s |
| Ursprünglicher fester Graph | 3,316861 | 17,43 % | 3,316803 | 40,64 s |
| Trigramm | 2,921505 | 24,98 % | – | – |
| Viergramm | 2,812207 | 30,83 % | – | – |

Der lokale Graph trifft 65.905 von 360.448 Entscheidungen, die
Zufallskontrolle 65.473. Jedes Netz sieht dieselben 45.056 Testziele.
Keine der sieben Bedingungen gewinnt 0,0001 Nats durch neue Spuren.
Die gemeinsame Phase verwendet 944 Updates auf 332.288 Zielen, die
früh gestarteten Kontrollen 1.024 auf 360.448. Der späte Nullstart
erhält keine Information aus den ausgelassenen Fenstern. Der Anteil
aus dem ersten Wachstumsschritt fehlt dort auch im Datenbudget.

## Zerlegung nach dem [Versuchsplan](direct-local-polarity-books-protocol.md)

Positive Werte bedeuten geringeren Verlust durch die genannte Änderung.
Der Effekt jeder Polarität ist das Mittel über beide Einstellungen
der jeweils anderen Polarität.

| Änderung | Nats | Positive Graphen | Positive Bücher | Kriterium |
|---|---:|---:|---:|---|
| Lokale E-Quellen | +0,015626 | 8 | 4 | erreicht |
| Lokale I-Quellen | +0,001459 | 6 | 4 | verfehlt |
| Zusätzlicher gemeinsamer Nutzen | −0,000112 | 3 | 2 | verfehlt |
| Beträge an Ausgängen anfangs null | +0,021461 | 8 | 4 | erreicht |
| 80 weitere gemeinsame Updates bei Nullstart | +0,004691 | 8 | 4 | verfehlt |
| Zufallsplan gegenüber spätem Nullstart | −0,002470 | 3 | 0 | verfehlt |

Das negative Vorzeichen der Wechselwirkung ist klein und wechselt
zwischen Büchern. Die einfachere Initialisierung erklärt einen
wesentlichen Teil des Abstands zur ursprünglichen Referenz.
Der gesamte lokale Ansatz gewinnt 0,031384 Nats gegen den alten
Graphen, 0,017085 gegen zufällige Quellen und 0,009923 gegen den
früh gestarteten Nullstart. In allen drei Fällen profitieren acht
Graphen und vier Bücher. Die strengere Schwelle von 0,02 Nats
gegen jede Kontrolle wird **verfehlt**.

## Aufwand und Reproduktion

Die acht CPU-Prozesse der lokalen Entwicklung dauerten zusammen
167,74 s, die 56 anschließenden CUDA-Prozesse 2.386,51 s einschließlich
Bewertung und Export. Für ein einzeln trainiertes lokales Modell kommen
im Mittel 20,97 s Entwicklungsprozess zur gemeinsamen Phase hinzu.
Höchste gemeldete Prozess-RSS 292.276 KiB, beobachtete GPU-Spitze
234 MiB pro Prozess bei 500 ms Abtastung. Rechenkosten der
Zufallskontrolle enthalten denselben geteilten Plan.

~~~sh
python3 -B docs/benchmarks/tools/direct_local_polarity_books.py
python3 -B docs/benchmarks/tools/direct_local_polarity_books.py --export-dir /tmp/new-polarity-books
~~~

Die erste Zeile prüft [Wachstum, Kontakte und Messreihen](direct-local-polarity-books).
Die zweite wiederholt die Erzeugung und das Training mit CUDA und
den [festgelegten Werken](direct-local-polarity-books.sha256).
