# Die Reihenfolge bekannter Namensteile in neuen Python-Ausdrücken

**86 von 192 vollständigen Vierergruppen** löst das gemischt trainierte Netz. Der [vorab festgelegte Test](dialog-identifier-compound-protocol.md) verlangt 96. Gegenüber der besseren Einzelbedingung gewinnt es 86 Gruppen und verliert bei den übrigen Aufgaben 19 Treffer. Damit sind zwei der drei Kriterien erfüllt. Die Hauptprüfung scheitert an zehn fehlenden Gruppen.

Eine Gruppe verlangt etwa `preis_gesamt + 3` und `gesamt_preis + 3`, jeweils auf eine deutsche Anweisung mit und ohne Schlusspunkt. Das Modell schreibt jede Antwort selbst. Der Prüfer akzeptiert nur den verlangten Python-Ausdruck. Die 24 unbekannten Paare fehlen in beiden Richtungen im Training. Alle Einzelteile sind über dieselben Ports geübt. Bei den bekannten Paaren ist die Zusammenstellung mit der Rechenaufgabe neu.

## Vollständige Ausdrücke

Die ersten vier Spalten zählen je 384 neue Fälle bei der angegebenen Position des Namens. Für die Vierergruppen verwenden wir ausschließlich die beiden Endpositionen. Die mittlere Messung liegt nach neun, die letzte nach 18 Epochen.

| Training | Ende ohne Punkt | Ende mit Punkt | Mitte | Anfang | Neu Epoche 9 /192 | Neu Epoche 18 /192 | Bekannt Epoche 18 /192 | Andere Aufgaben /2.048 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| terminal | 320 | 0 | 0 | 0 | 0 | 0 | 0 | 713 |
| late | 8 | 234 | 0 | 0 | 0 | 0 | 0 | 544 |
| mix | 265 | 239 | 1 | 0 | 36 | 86 | 146 | 694 |
| stream | 266 | 277 | 0 | 0 | 11 | 90 | 117 | 593 |
| fast | 225 | 177 | 0 | 0 | 0 | 48 | 88 | 659 |
| middle | 0 | 0 | 52 | 27 | 0 | 0 | 0 | 455 |
| early | 0 | 0 | 22 | 69 | 0 | 0 | 0 | 574 |

Von 24 neuen Paaren gelingen `mix` fünf mit sämtlichen acht Rechenoperationen, beiden Richtungen und beiden Endungen. Bei den bekannten Paaren sind es 14. Bei allen vier Positionen zusammen schafft keines der sieben Netze auch nur eine Operation in beiden Richtungen für ein neues Paar. Die beiden Arme `middle` und `early` wurden nur an ihrer eigenen Position trainiert. Für sie ist die strenge Gruppe mit zwei Endpositionen ein reiner Transfertest.

## Welche Teile gehen verloren?

- **Der Schlusspunkt reicht für einen großen Effekt.** Das auf ein Ende ohne Punkt trainierte Netz löst 320 von 384 Anfragen in seiner geübten Form. Eine weitere Eingabe für den Punkt und die damit verbundene Verarbeitungszeit reichen, um alle 320 Erfolge zu verlieren.
- **Bei früher Nennung bleibt die Rechenaufgabe verfügbar.** `early` erzeugt bei dieser Position 384 syntaktisch gültige Ausdrücke mit richtigem Operator und richtiger Zahl. Bei 202 wiederholt sich ein Namensteil und bei 113 stehen beide Teile in umgekehrter Reihenfolge. Nur 69 Ausdrücke stimmen. Keines der 192 Paare mit gleichem Operator und gleicher Zahl gelingt in beiden Richtungen. Bei bekannten Namen sind es 95 Ausdrücke und 12 Paare.
- **Auch der Abfall bei mittlerer Nennung betrifft vor allem den Namen.** `middle` wiederholt bei dieser Position in 320 Fällen einen Teil. Nur 14 von 192 Paaren gelingen in beiden Richtungen. `mix` erreicht am Ende ohne Punkt 97 solche Paare, mit Punkt 95. Dort sind 94 und 117 Wiederholungen zu sehen.
- **Zwei aufeinanderfolgende Beispiele** (`stream`) liefern vier zusätzliche neue Gruppen gegenüber `mix`, aber 29 weniger bekannte Gruppen und 101 weniger Treffer auf den übrigen Fragen. Das ist eine Beobachtung bei einem Start. Die gekoppelte Änderung von Rückkontakten und Zelldynamik (`fast`) erreicht nur 48 neue Gruppen.

[Ersetzte Ausgabetokens](dialog-identifier-compound-return.md) prüfen, welchen Anteil die zuletzt ausgegebenen Namensteile an den Wiederholungen haben. Weitere Untersuchungen vergleichen [dieselben 96 Fragen mit Qwen](dialog-identifier-compound-reference.md), [gleich lange Vorspänne](dialog-identifier-compound-prefix.md) und [gezielte Zustandswechsel](dialog-identifier-compound-transfer.md). Das [Folgeexperiment](dialog-identifier-compound-blocks-protocol.md) verändert bei identischen Beispielen, welche Namen innerhalb eines Lernschritts verglichen werden.

## Aufwand und Kontrolle

Festes Vokabular mit 514 Ein- und 514 Ausgängen. Jeder Lauf wächst von 1.188 auf 1.220 Neuronen und endet mit 47.620 Synapsen. 4.536 Aktualisierungen je Netz, 999.270 Antwortziele, 6,16 bis 6,25 Millionen Übergänge, Start 16464. Die Trainingsverluste in der letzten Epoche reichen von 0,0831 bis 0,1455. Die Ergebnisse sind Entwicklungswerte eines Starts.

| Lauf | Training s | CPU s | Max. RSS KiB | Beobachteter GPU-Speicher MiB | Drei Prüfungen s |
| --- | ---: | ---: | ---: | ---: | ---: |
| terminal | 449,80 | 373,89 | 354512 | 522 | 42,90 |
| late | 389,30 | 348,81 | 373304 | 330 | 21,41 |
| mix | 367,30 | 347,41 | 385072 | 362 | 20,94 |
| stream | 579,16 | 552,09 | 386408 | 426 | 22,22 |
| fast | 531,60 | 285,79 | 385188 | 330 | 23,83 |
| middle | 356,28 | 354,92 | 374048 | 458 | 21,22 |
| early | 355,72 | 351,62 | 375912 | 330 | 20,86 |

RTX 3060 mit gleichzeitiger Nutzung. Die GPU-Angaben sind Stichproben, die Laufzeiten keine isolierte Geschwindigkeitsmessung. Die drei Prüfungen pro Netz umfassen zweimal 3.072 und einmal 2.048 freie Antworten. Zusammen ergeben sich 57.344 Ausgaben. Die [Messdateien](dialog-lexicon/) enthalten die Antworten, Kurven und Ressourcenwerte. Die Prüfung rekonstruiert die Aufgaben und wertet die Rohantworten erneut aus.

~~~sh
python3 -B docs/benchmarks/tools/dialog_identifier_compound.py \
  docs/benchmarks/dialog-lexicon/compound-*-16464.json.gz
~~~

Die letzte Zeile lautet `primary 86 86 -19 False`.
