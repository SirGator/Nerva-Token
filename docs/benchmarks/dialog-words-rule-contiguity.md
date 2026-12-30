# Hilft die zeitliche Nachbarschaft gleichbedeutender Aufträge?

**Im Pilotversuch bleibt der vermutete Vorteil aus.** Bei zwei
aufeinanderfolgenden Aufgaben gelang mit gleichbedeutenden
Positionswörtern die volle Übertragung bei 33 von 96 neuen Paaren.
Mit demselben Positionswort waren es 26. Der Zuwachs kam von einem
einzigen der vier Startwerte. Zudem sank die Zahl der richtigen
Einzelantworten auf unbekannte Anweisungen um neun.

## Vergleich am Trainingsende

Für jede Gruppe musste das Netz bei demselben gerichteten Wortpaar alle
zwölf geübten und alle vier ungeübten Anweisungen richtig beantworten.
Die Auswertung erfordert immer das richtige Wort mit Schlusspunkt.
Jeder Startwert wurde mit zwei verschiedenen Lücken trainiert.
Die [fünf Übungspläne](dialog-words-rule-contiguity-protocol.md) haben
dieselben Fragen pro Update. Nur beim Wechsel der verlangten Position
ändert sich auch die Reihenfolge der Zielwörter.

| Übungen | Geübte /96 | Ungeübte /96 | Alle /96 | Ungeübte einzeln /384 | Alle je Start 16530 bis 16533 |
| --- | ---: | ---: | ---: | ---: | --- |
| Verbunden, gleiches Wort | 96 | 26 | 26 | 241 | 11, 0, 12, 3 |
| Verbunden, gleiche Position anders formuliert | 95 | 33 | 33 | 232 | 11, 0, 12, 10 |
| Verbunden, andere Position | 96 | 26 | 26 | 238 | 11, 2, 2, 11 |
| Getrennt, gleiches Wort | 90 | 9 | 8 | 187 | 3, 0, 0, 5 |
| Getrennt, gleiche Position anders formuliert | 91 | 22 | 21 | 194 | 5, 0, 11, 5 |

Die vorab festgelegten Anforderungen an die Übertragung werden verfehlt.
Der Vorteil gegenüber der verbundenen Wiederholung beträgt sieben von
geforderten 20 Gruppen. Bei getrennten Aufgaben beträgt der Vorteil 13.
Die Differenz der Gewinne ist damit −6 gegenüber dem geforderten +16.
Der Vergleich mit der jeweils anderen Position ergibt +7 gegenüber
dem Ziel +12. Die 95 Gruppen mit allen geübten Anweisungen liegen über
der Mindestzahl von 80.

## Was die beiden Lücken zeigen

Fehlten Anweisungen mit „Nenne“ und „Zeige“, gelangen beim verbundenen
Wechsel zwischen gleichbedeutenden Wörtern 20/48 Gruppen gegenüber 14/48
bei Wiederholung. Fehlten Anweisungen mit „Streiche“ und „Überspringe“,
waren es 13/48 gegenüber 12/48. Bei Wechsel auf die jeweils andere
Position zerfällt sogar der gemeinsame Wert 26/96 in 24/48 und 2/48.
Ein einzelner Summenwert verdeckt, wie stark die Antwort von der
Aufteilung und dem Start abhängt.

Bei beiden Varianten mit derselben verlangten Position gelangen in den
verbundenen Verläufen mehr vollständige Gruppen als bei getrennten.
Das kann auch an der längeren Rückwärtsrechnung oder der zusätzlichen
Frage im Zustand liegen. Die Daten isolieren keinen spezifischen
Vorteil durch die benachbarte Erfahrung gleichbedeutender Anweisungen.

## Reproduktion

40 Graphen auf der CPU. Gemessen wurden 6.880,068 CPU-Sekunden
für das Training, 95,239 für die freien Antworten und 1,235 für die
Exporte. Höchster beobachteter Prozess-RSS 118.124 KiB.

~~~sh
python3 -B docs/benchmarks/tools/dialog_word_rule_contiguity.py \
  docs/benchmarks/dialog-words/rule-contiguity.json.gz
~~~

[Protokoll](dialog-words-rule-contiguity-protocol.md) · [Antworten und Aufwand](dialog-words/rule-contiguity.json.gz) · [Prüfung](tools/dialog_word_rule_contiguity.py)
