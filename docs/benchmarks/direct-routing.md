# Signalübertragung an der Quelle

Nach einem Trainingsdurchgang über acht Bücher liefert die bisherige
Übertragung mit b = 0 und g = 0,5 den geringsten mittleren
Validierungsverlust auf pg12, pg45 und pg36. Jeder der zwölf Läufe
beginnt mit demselben Graphen 14841. Die [Auswahlregel](direct-routing-protocol.md)
verlangt mindestens 0,02 Nats Gewinn für eine Wiederholung.

| g | NLL bei b = 0 | Treffer / 16.896 | NLL bei b = −1 | Treffer / 16.896 |
|---:|---:|---:|---:|---:|
| 0 | 3,270765 | 3.035 | 3,362990 | 2.833 |
| 0,5 | 3,259674 | 3.068 | 3,328826 | 2.863 |
| 2 | 4,883479 | 206 | 3,299839 | 2.817 |
| 8 | 3,502278 | 2.622 | 3,480152 | 2.452 |
| 32 | 4,790257 | 218 | 4,797269 | 206 |
| 128 | 4,817249 | 155 | 4,814427 | 156 |

Die beste Alternative bei b = g = 0 sendet die halbe Quellaktivität
linear weiter. Gegenüber der Referenz steigt der Verlust um 0,011091
Nats. Beide behalten die tanh-Aktivierung und dieselben synaptischen
Mechanismen. Die großen Verluste bei g = 2 und b = 0 sowie bei g ≥ 32
sind kein monotoner Trend. Bei g = 2 gelingen 206 Treffer
mit b = 0 und 2.817 Treffer mit b = −1. Die Veränderung von b ändert auch die Signalstärke
bei kleinen Quellaktivitäten.

Die [gekreuzten Vorgeschichten](direct-interaction.md) zeigen bei
aktivem Schreiben 0,00600 % gemischten Anteil an der zentrierten
Variation in der Referenz und 0,00372 % bei linearer Quellübertragung.
Gegenüber der additiven Näherung sinkt die NLL um 0,000190 in der
Referenz und steigt bei linearer Übertragung um 0,000173. Bei
abgeschaltetem Schreiben sind es 0,000119 Verbesserung und 0,000207
Verschlechterung. Diese Größen erlauben keinen belastbaren Schluss auf
den Nutzen für die Sprachqualität.

Die zwölf CPU-Kindprozesse liefen summiert 9.333,52 Sekunden mit bis
zu 50.180 KiB RSS. Die vier Auswertungen der gekreuzten Vorgeschichten
benötigten summiert 183,87 Sekunden mit maximal 49.144 KiB RSS.
Alle zwölf eingefrorenen Modelle sind jeweils 1.984.625 Bytes groß.

[Messungen](direct-routing/results.tsv) ·
[Projektionen](direct-routing/interaction/results.tsv) ·
[Kontraste](direct-routing/interaction/summary.tsv)

```bash
python3 -B docs/benchmarks/tools/direct_routing.py --report docs/benchmarks/direct-routing
python3 -B docs/benchmarks/tools/direct_cell_interaction.py routing docs/benchmarks/direct-routing --report docs/benchmarks/direct-routing/interaction
```
