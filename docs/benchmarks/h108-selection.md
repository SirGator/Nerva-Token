# H108 · Gleiche Wachstumsmenge, unterschiedliche Kontaktwahl

**Die Rangfolge nach lokaler Kovarianz brachte keinen nachweisbaren
Zusatznutzen.** Verglichen mit zufälliger Auswahl stieg die mittlere
Validierungs-NLL auf Buchtext um 0,00653 und auf Geschichten um 0,00666
Nats. Beide Ergebnisse verfehlen die [vorab gesetzte Schwelle](h108-selection-protocol.md)
von 0,010 Nats Verbesserung. Das bessere Ergebnis gegenüber der festen
Topologie im [ersten Versuch](h108.md) lässt sich schon mit einer
Vergrößerung des Graphen durch zufällig ausgewählte Kontakte erzielen.

## Vergleich der Endzustände

Die Tabellen zeigen die Mittelwerte aus den fünf Starts 14201 bis
14205 nach 90.112 Trainingszielen. Alle Bedingungen verwenden Oja-Lernen,
die gleiche Reihenfolge und dieselben anfänglichen 16.000 Synapsen.
Mit Wachstum entstehen genau 384 weitere, alle bleiben bestehen. Die
Spalte „Ziele“ zählt Ausgabeneuronen mit mindestens einer neuen Kante,
„Maximum“ die größte Zahl neuer Kontakte an einer einzelnen Ausgabe,
jeweils über die fünf Graphen gemittelt. Das Vokabular hat 135 Einträge.

| Buchtext | NLL | Richtige Tokens / 7.040 | Ziele | Maximum | Training in s |
|---|---:|---:|---:|---:|---:|
| Fester Graph | 3,56591 | 1.220 | 0 | 0 | 132,4 |
| Beide Enden zufällig | 3,54535 | 1.229 | 127,8 | 7,8 | 129,8 |
| Quelle zufällig | 3,54537 | 1.249 | 111,4 | 15,4 | 130,5 |
| Ziel zufällig | 3,54198 | 1.232 | 127,8 | 7,8 | 131,8 |
| Kovarianz | 3,55188 | 1.204 | 112,2 | 13,2 | 128,0 |
| Innerhalb jeder Folge zentriert | 3,55007 | 1.222 | 112,2 | 12,8 | 133,9 |

| Geschichten | NLL | Verbpaare / 160 | Freie Paare / 160 | Ziele | Maximum | Training in s |
|---|---:|---:|---:|---:|---:|---:|
| Fester Graph | 0,67738 | 152 | 158 | 0 | 0 | 107,7 |
| Beide Enden zufällig | 0,66297 | 139 | 150 | 127,8 | 7,8 | 110,9 |
| Quelle zufällig | 0,66530 | 145 | 141 | 89,0 | 17,4 | 108,9 |
| Ziel zufällig | 0,66430 | 139 | 142 | 127,8 | 7,8 | 113,2 |
| Kovarianz | 0,66963 | 115 | 120 | 91,8 | 16,0 | 116,3 |
| Innerhalb jeder Folge zentriert | 0,66583 | 131 | 131 | 92,8 | 15,8 | 116,3 |

Pro Start gelten dieselben 32 Paare. Ein Verbpaar umfasst zwei korrekte
Vorhersagen bei vorgegebenem Zwischensatz. Bei freien Paaren erzeugt
das Modell nach dem Tier alle Folgetokens selbst. Beide Fortsetzungen
müssen die Grammatik und das jeweils richtige Verb treffen. Der
Zwischensatz darf einer von 16 zulässigen Sätzen sein. Deshalb kann
die Zahl gültiger freier Paare höher liegen als die der Verbpaare.

## Schwankungen zwischen Initialisierungen

| Vergleich | 14201 | 14202 | 14203 | 14204 | 14205 |
|---|---:|---:|---:|---:|---:|
| NLL-Gewinn Kovarianz gegenüber Zufall, Buch | −0,0069 | −0,0059 | −0,0299 | 0,0050 | 0,0050 |
| NLL-Gewinn Kovarianz gegenüber Zufall, Geschichten | −0,0050 | −0,0055 | 0,0062 | −0,0147 | −0,0142 |
| Freie Paare, fester Graph | 32 | 32 | 32 | 32 | 30 |
| Freie Paare, Zufall | 32 | 32 | 32 | 26 | 28 |
| Freie Paare, Kovarianz | 32 | 24 | 32 | 13 | 19 |

Die Kovarianzregel erreicht bei zwei von fünf Buchstarts und einem
von fünf Geschichtenstarts eine kleinere NLL als Zufall. Bei den
Geschichten konzentriert sich das Wachstum auf weniger Ausgabeneuronen.
Die getrennte Zentrierung pro Folge gewinnt gegenüber der gepoolten
Kovarianz elf gültige freie Paare zurück. Sie bleibt 19 Paare hinter
Zufall. Die Konzentration allein erklärt die Unterschiede noch nicht.
Bei zufälligem Ziel und bester Quelle treten ebenfalls Ausfälle auf.

Für künftige Qualitätsvergleiche behalten wir den festen Graphen
als Referenz. Die getestete Synaptogenese verbindet nur innere Zellen
mit Ausgaben. Die Ergebnisse begrenzen die Aussage über diese konkrete
Auswahl und dieses Budget. Die fünf Starts auf derselben Validierung
sind keine fünf unabhängigen Textstichproben.

## Reproduktion und Ressourcen

Alle wachsenden Graphen durchlaufen pro Trainingslauf 5.875.662.848
Kantenbesuche im Vorwärtslauf, der feste Graph 5.767.168.000.
Die Prozesslaufzeiten der 60 Durchläufe summieren sich auf
7.530 Sekunden, maximal 36.884 KiB RSS je Prozess. Es liefen bis
zu neun Prozesse auf dem Ryzen 9 7900X und zeitweise weitere Versuche
parallel. Aus den Laufzeiten folgt keine präzise Rangfolge der Verfahren.

```sh
d=docs/benchmarks
python3 -B "$d/tools/direct_signal.py" --endpoints --jobs 9 \
    --archive "$d/h108-selection.tsv" --free-archive "$d/h108-selection-free.tsv"
python3 -B "$d/tools/h108_selection.py"
```

[Framework-Regeln](https://github.com/SirGator/NERVA/blob/main/docs/research/shared-foundation.md)
· [240 Messzeilen](h108-selection.tsv) · [1.920 Fortsetzungen](h108-selection-free.tsv)
· [Budget- und Ergebniskontrolle](tools/h108_selection.py)
