# Die Zellen profitieren unterschiedlich von eigener Rückkopplung

Die stärkere positive Übertragung und die je Zelle gelernte
Rückkopplung senken den Verlust auf allen acht Bestätigungsgraphen.
Die direkten Ausgabeneuronen treffen **75.021 von 360.448** Zielen
statt 69.740. Jeder dieser Graphen sieht dieselben vier Prüfbücher.
Die 360.448 Vorhersagen sind daher keine unabhängigen Versuche.

## Auswahl auf drei Graphen

Im [vorab festgelegten Vergleich](direct-local-cell-protocol.md)
beginnen pro Graph alle 24 Einstellungen nach 80 lokalen Lernfenstern
mit denselben Partnern und Anfangszuständen. Der Versatz folgt SGD
oder einem langsameren AdamW. Den Rückkopplungskoeffizienten lernen
wir gemeinsam oder individuell mit AdamW. Die Tabelle zeigt Nats
je Folgetoken auf den drei Validierungsbüchern nach 944 weiteren
Fenstern. Kleinere Werte sind besser.

| Steigung | SGD, gemeinsam | SGD, einzeln | Langsam, gemeinsam | Langsam, einzeln |
|---:|---:|---:|---:|---:|
| 2 | 3,187400 | 3,161992 | 3,180868 | 3,164020 |
| 3 | 3,176160 | 3,155898 | 3,171681 | 3,157127 |
| 4 | 3,168477 | 3,150931 | 3,166341 | 3,151578 |
| 6 | 3,155267 | 3,142341 | 3,156426 | 3,145815 |
| 8 | 3,149821 | 3,137684 | 3,149161 | 3,141585 |
| 16 | 3,141699 | **3,130682** | 3,136913 | 3,135611 |

Die beste Steigung liegt wieder am Rand der Auswahl. Mit einzelnen
Koeffizienten bringt langsameres Lernen des Versatzes bei keiner
Steigung einen zusätzlichen Gewinn. Der mittlere Vorteil der
individuellen Rückkopplung über beide Versatzverfahren sinkt von
0,021128 Nats bei g = 2 auf 0,006159 bei g = 16.

## Bestätigung auf 16443 bis 16450

| Steigung und Rückkopplung | NLL | Treffer | Top 1 | NLL ohne Spurbildung |
|---|---:|---:|---:|---:|
| 2, gemeinsam | 3,234350 | 69.740 | 19,348 % | 3,234197 |
| 16, gemeinsam | 3,188277 | 73.172 | 20,300 % | 3,188538 |
| 16, einzeln | **3,177633** | **75.021** | **20,813 %** | 3,177869 |

Bei gleichem SGD-Versatz gewinnt die höhere Steigung zuerst 0,046073
Nats. Die individuelle Rückkopplung bringt weitere 0,010644 Nats.
Beide Schritte verbessern jedes Buch und jeden Graphen im jeweiligen
Mittel. Der Gesamtgewinn von 0,056717 Nats erfüllt die Kriterien.
Er reicht von 0,046808 bis 0,067771 je Graph. Für pg1497, pg3207,
pg1232 und pg5827 beträgt er 0,047046, 0,057767, 0,046035 und
0,076020. Diese Bücher wurden [bereits ausgewertet](direct-local-positive.md).
Das Trigramm erzielt dort mit 2,921505 Nats weiterhin den geringeren Verlust.

Bei g = 16 sinkt der gemeinsame Koeffizient von 0,3 auf 0,1445.
Einzeln gelernt liegt er am Ende in den Eingängen im Mittel bei
0,1761, im Kern bei 0,2168 und in den Ausgängen bei 0,1372. Die
Änderung im Kern ist somit im Mittel am kleinsten. Die Werte allein
belegen keine längere Kontextnutzung. Ohne neue kurzfristige
synaptische Spuren während der Prüfung verschlechtert sich die beste
Variante lediglich um 0,000236 Nats. Die Sequenzen umfassen je 23
Tokens englischer Prosa. Die Wirkung bei freien Antworten bleibt offen.

## Reproduktion

[Auswahl](direct-local-cell/selection/) und [Bestätigung](direct-local-cell/confirmation/)
enthalten die Kontaktpläne, Messreihen und Prüfsummen. Das
[Auswertungsprogramm](tools/direct_local_cell.py) prüft 96 verschiedene
Endstände, rekonstruiert die Auswahl und wertet die Kontrollen aus.

~~~sh
python3 -B docs/benchmarks/tools/direct_local_cell.py
python3 -B docs/benchmarks/tools/direct_local_cell.py --books BUECHER --export-dir AUSWAHL
python3 -B docs/benchmarks/tools/direct_local_cell.py --books BUECHER --selection AUSWAHL --export-dir PRUEFUNG
~~~

Die elf lokalen Lernläufe auf der CPU benötigen summiert 189,17 s
bei maximal 50.008 KiB RSS. Für alle 96 CUDA-Prozesse zusammen sind
es 3.441,30 s, maximal 292.540 KiB RSS und beobachtete 234 MiB
GPU-Speicher pro Prozess bei Abtastung alle 500 ms. Kurze Spitzen
können fehlen. Das gemeinsame Training der drei Bestätigungsvarianten
dauert im Mittel 33,98, 34,11 und 34,30 s in Tabellenreihenfolge.
Die 526 Momentpaare für einzelne Koeffizienten belegen zusätzlich
12.624 Bytes beim Training. Alle Varianten behalten die 135 direkten
Ein- und Ausgänge und 31.891 Kontakte.
