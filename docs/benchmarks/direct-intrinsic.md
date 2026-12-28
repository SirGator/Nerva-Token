# Individuelle Rekurrenz und Lernrate der Zellparameter

Beim Start 14831 lernt das Netz mit einer langsameren Anpassung des
Zellbias und schnellen individuellen Änderungen der Rekurrenz im Mittel
0,011962 Nats besser als die Referenz. Die [vorab gesetzte Schwelle](direct-intrinsic-protocol.md)
von 0,02 für Wiederholungen wird verfehlt. Bei der häufigsten Vorhersage
gehen 25 von 16.896 Treffern verloren. Alle Ergebnisse stammen aus der
Validierung mit einem Graphen pro Einstellung.

## Mittlerer Verlust je Token

| Bias | Gemeinsame Rekurrenz | Individuell SGD | Individuell AdamW × 0,1 | Individuell AdamW × 1 |
|---|---:|---:|---:|---:|
| SGD | 3,263062 | 3,495076 | 3,492054 | 3,491873 |
| AdamW × 0,1 | 3,252501 | 3,274969 | 3,261465 | 3,251100 |
| AdamW × 1 | 3,278737 | 3,326155 | 3,306671 | 3,284429 |

Die Änderung des Bias-Optimierers bei gemeinsamer Rekurrenz erklärt
rechnerisch bereits 0,010561 der Differenz zur Referenz. Sie erreicht
3.084 Treffer gegenüber 3.023 mit der Referenz und 2.998 mit der
ausgewählten Kombination. Die gemeinsame Rekurrenz endet hier bei
−0,184206. Die Mittelwerte der ausgewählten individuellen Faktoren
sind 0,006644 an Eingängen, −0,107368 in inneren Zellen und −0,077967
an Ausgängen. Mit einfachen SGD-Schritten pro Zelle bleiben alle drei
Mittelwerte nahe dem Startwert 0,3. Dieser Unterschied ist mit den
unterschiedlichen Summen der Gradienten vereinbar. Die Mittelwerte
allein belegen keinen Wirkmechanismus.

## Gekreuzte Kontexte

Beim [Kreuzen der Vorgeschichte mit dem letzten Token](direct-interaction.md)
erklärt der gemischte Anteil in der Referenz 0,00593 % der zentrierten
Variation und in der Auswahl 0,01024 %. Entfernen dieses Anteils ändert
23 beziehungsweise 27 von 2.304 Entscheidungen. Die Treffer steigen in
der Referenz von 405 auf 408 und sinken in der Auswahl von 397 auf 395.
Der Vorteil des vollständigen Modells im Verlust beträgt 0,000165
beziehungsweise 0,000338 Nats. Bei abgeschalteten Schreibvorgängen
liegen die Vorteile bei 0,000176 und 0,000359. Es fehlt ein belastbarer
Hinweis auf eine wesentliche Zunahme der Kontextnutzung.

Die zwölf CPU-Kindprozesse liefen summiert 10.326,58 Sekunden mit bis
zu 50.072 KiB RSS. Die vier Kreuzungen benötigten zusammen 206,87 Sekunden
und bis zu 48.116 KiB RSS. Zwei zusätzliche AdamW-Zustände benötigen
25.248 Bytes während des Trainings. Alle 12 Varianten behalten die
direkten Ein- und Ausgabeports bei. Die Messwerte für
jede Kreuzung und ihre additive Kontrolle können aus den Projektionen
erneut geprüft werden.

[Lernkurven](direct-intrinsic/results.tsv) ·
[Projektionen](direct-intrinsic/interaction/results.tsv) ·
[Kontraste](direct-intrinsic/interaction/summary.tsv)

```bash
python3 -B docs/benchmarks/tools/direct_intrinsic.py --report docs/benchmarks/direct-intrinsic
python3 -B docs/benchmarks/tools/direct_cell_interaction.py intrinsic docs/benchmarks/direct-intrinsic --report docs/benchmarks/direct-intrinsic/interaction
```
