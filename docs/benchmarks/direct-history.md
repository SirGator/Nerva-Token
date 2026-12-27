# Wie weit wirkt die Vorgeschichte in Prosa?

Wenn die letzten drei Tokens unverändert bleiben, kostet der Austausch
der übrigen Vorgeschichte im Mittel **0,0067 Nats pro Ziel**. Bei zwei
Tokens sind es 0,0477 und bei einem 0,4561. In allen drei Graphen liegt
der Mehrverlust ab drei Tokens unter 0,01 Nats. Keiner erreicht die
[vorab gesetzte Schwelle](direct-history-protocol.md) von 0,02 Nats
für einen praktischen Vorteil durch den älteren Kontext.

## Gleiche Vorhersagen prüfen

Wir verwendeten die eingefrorenen [Buchmodelle](direct-library.md)
14804 bis 14806 mit 526 Zellen, 32.000 Synapsen und 135 direkten
Eingängen und Ausgängen. Jedes sah beim Lernen dieselben 16.384 Blöcke.
Die drei Validierungsbücher pg12, pg45 und pg36 lieferten je 256 Blöcke.
Die unveränderte Auswertung reproduzierte sämtliche neun Trefferzahlen
über jeweils 5.632 Positionen. Bei der Berechnung des mittleren
Verlusts mit doppelter Genauigkeit betrug die größte Abweichung
weniger als 0,000005 Nats.

Wir veränderten nur den Anfang jedes Blocks. Die Ersatzwörter stammten
aus einem um 127 Blöcke versetzten Text desselben Buchs. Die letzten
k Tokens vor dem Ziel, ihre Position, die Zeit seit der ersten Eingabe
und die Häufigkeiten an jeder Position blieben erhalten. Ein Schnitt
lieferte bei fortlaufender Verarbeitung mehrere Vorhersagen mit
unterschiedlichem k. Pro k betrachten wir immer die Positionen 12 bis
22, also dieselben 8.448 Ziele pro Modell. Die folgenden Trefferzahlen
und Wechsel des wahrscheinlichsten Tokens sind über alle drei Modelle
summiert. Der Nenner beträgt 25.344. Die KL-Divergenz misst die
Veränderung der gesamten Ausgabeverteilung gegenüber dem Original.

| Unveränderte Vorgänger | NLL | Mehrverlust | Treffer | Wechsel | Mittlere KL |
|---|---:|---:|---:|---:|---:|
| Alle | 3,250851 | 0 | 4.619 | 0 | 0 |
| 0 | 6,160584 | 2,909733 | 530 | 24.548 | 2,879685 |
| 1 | 3,706937 | 0,456086 | 2.715 | 16.950 | 0,457527 |
| 2 | 3,298509 | 0,047658 | 4.413 | 5.690 | 0,039491 |
| 3 | 3,257573 | 0,006722 | 4.648 | 2.118 | 0,005909 |
| 4 | 3,251899 | 0,001049 | 4.613 | 989 | 0,001238 |
| 5 | 3,251306 | 0,000455 | 4.624 | 571 | 0,000424 |
| 8 | 3,250858 | 0,000008 | 4.616 | 117 | 0,000016 |
| 11 | 3,250866 | 0,000015 | 4.618 | 47 | 0,000004 |

Bei drei erhaltenen Tokens wechseln noch 2.118 erste Plätze. Der
veränderte Verlauf erzielt sogar 29 Treffer mehr, obwohl der
mittlere Verlust steigt. Eine messbare Zustandswirkung stellt deshalb
noch keinen verlässlichen Qualitätsgewinn dar.

## Vergleich mit Häufigkeitsmodellen

| Ordnung | Original-NLL | Treffer von 8.448 | Ab wie vielen Vorgängern exakt gleich? |
|---|---:|---:|---:|
| Unigramm | 4,52385 | 363 | 0 |
| Bigramm | 3,38710 | 1.130 | 1 |
| Trigramm | 2,87652 | 2.255 | 2 |
| Viergramm | 2,76334 | 2.720 | 3 |

Ab der angegebenen Länge stimmen alle 135 Wahrscheinlichkeiten der
jeweiligen Referenz exakt mit der unveränderten Variante überein. Das
Viergramm ist auf diesen Zielen um 0,488 Nats besser als der vollständige
neuronale Verlauf. Bereits beim Trigramm besteht ein Rückstand von
0,374 Nats. Daher lohnt es sich, die gemeinsame Nutzung weniger
benachbarter Tokens zu untersuchen. Diese Referenzen haben eigene
Zähltabellen und fließen ausschließlich in den Vergleich ein.

Die künstliche Textnaht kann selbst Fehler verursachen. Die Messung
entscheidet weder über die gesamte Kontextkapazität noch über die
Qualität langer freier Ausgaben.

## Reproduktion

Die vier CPU-Prozesse benötigten zusammen 1.331,64 s, maximal 84.064 KiB
RSS je Prozess. Der Prüfstand speichert zwischenzeitlich Verteilungen
für den Vergleich. Die neuronale Ausführung verwendet allein ihren
fortlaufenden Zustand. [Einzelmessungen](direct-history/results.tsv)
und [Zusammenfassung](direct-history/summary.tsv) enthalten alle Längen.

~~~bash
python3 -B docs/benchmarks/tools/direct_history.py --report docs/benchmarks/direct-history
python3 -B docs/benchmarks/tools/direct_history.py --models ../../Messungen/NERVA-Token-Library-14804 --jobs 3
~~~
