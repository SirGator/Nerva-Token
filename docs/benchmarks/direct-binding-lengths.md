# Zwei zeitliche Abstände im selben Graphen

**Kein Lauf erreicht die geforderten 34 von 48 Fragepaaren bei beiden
Längen.** Die beste Reihenfolge kommt bei kurzen Geschichten auf 34 und
nach einem Zwischensatz auf 21. Deshalb bleiben die zurückgehaltenen
Testkombinationen für diese Messreihe geschlossen.

Jeder der sechs Läufe verwendet dieselben 672 verschiedenen Trainingssätze
mit identischer Häufigkeit. In der langen Fassung folgt nach den beiden
Ortsbeschreibungen „Auf dem Weg raschelt Laub.“. Nach dem Training muss
der Graph zu jeder Szene die Antworten auf zwei verschiedene Fragen
einschließlich der zweiten Ortsangabe und des Endsymbols frei erzeugen.
Das [Protokoll](direct-binding-lengths-protocol.md) beschreibt Abfolge
und Auswahl. Alle Werte stammen vom Entwicklungsstart 14701.

| Abfolge | Bekannt kurz / lang, je 168 | Neue Kombination kurz / lang, je 48 | Ohne Schreiben kurz / lang, je 48 | Neuer Zwischensatz / 48 |
|---|---:|---:|---:|---:|
| mixed | 6 / 7 | 4 / 4 | 1 / 0 | 0 |
| interleaved | 11 / 5 | 2 / 1 | 1 / 0 | 0 |
| short-first | 15 / 167 | 4 / 26 | 0 / 0 | 16 |
| long-first | 158 / 8 | 22 / 0 | 1 / 0 | 0 |
| short-then-mix | 152 / 148 | 23 / 20 | 6 / 0 | 9 |
| long-then-mix | 161 / 139 | 34 / 21 | 10 / 0 | 4 |

## Wo die Aufgaben auseinanderlaufen

Bei einem einzigen Längenwechsel bleiben die zuletzt geübten Szenen im
Training klar im Vorteil. Bereits vor dem Wechsel treffen short-first
und long-first jedoch erst 170 von jeweils 336 ersten Verben bei ihrer
jeweils geübten Länge. Das Endergebnis belegt deshalb für sich genommen
kein Vergessen einer bereits sicher beherrschten Fähigkeit.

In der besten Folge verbessert sich während der letzten 3.024 Updates
die Zahl der ersten richtigen Verben auf bekannten langen Beispielen
von 200 auf 307 von 336. Auf kurzen Beispielen steigt sie von 237 auf
328. Ein längeres gemeinsames Training ist damit eine prüfbare Möglichkeit.
Auf der Validierung nach dem neuen Zwischensatz „Über dem Tal liegt
Nebel.“ gelingt dieser Folge nur viermal das ganze Fragepaar. Hier
ändern sich auch die verwendeten Wörter. Die Wirkung von Zeit allein
lässt sich daraus nicht bestimmen.

Sechs CPU-Prozesse benötigten zusammen 21.241,75 s bei bis zu 23.024 KiB
RSS pro Prozess. Pro Lauf wurden 4.064.256 Ziele über 12.096 Updates
einschließlich aller drei Lernphasen verarbeitet. Alle Versuche verwenden
eine feste Struktur und das gleiche zusätzliche Gewicht für beide Verben.

[Verläufe und Ressourcen](direct-binding-lengths/results.tsv) ·
[Freie Ausgaben](direct-binding-lengths/free.tsv) ·
[Studie zur kurzen Form](direct-binding-blocks.md)

~~~bash
python3 -B docs/benchmarks/tools/direct_lengths.py --report docs/benchmarks/direct-binding-lengths
python3 -B docs/benchmarks/tools/direct_lengths.py --jobs 6
~~~
