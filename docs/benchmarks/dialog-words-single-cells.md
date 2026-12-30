# Wann ändert der Tausch einer Zelle die Antwort?

Im Graphen 16772 verändert der Zustand **einer bestimmten inneren
Zelle** die spätere Tokenwahl. Direkt vor dem Namen in der Frage
wechselt durch den Tausch von Zelle 163 bei **23 von 77** zuvor
richtigen Antwortpaaren die Entscheidung in beiden Richtungen. Der
Effekt betrifft sieben verschiedene Endsilbenpaare dieses Graphen.
Bei den 31 anderen Einzelzellen treten in denselben Fällen keine
solchen Doppelwechsel auf. Sämtliche 23 Treffer stammen aus diesem
einen Graphen.

## Messung

Wir betrachten die [Zellen mit der besten Trennung](dialog-words-population.md)
auf den **bekannten** Wortanfängen. Es gibt je Graph maximal zwölf
Endsilbenpaare mal fünf Zeitpunkte. Die kalibrierte Zelle steht fest,
bevor wir ihre Wirkung auf neue Wörter abfragen. Die Eingriffe erfolgen
auch dann, wenn die ausgewählte Schwelle auf neuen Wörtern versagt.

* A nennt den Namen, nach dem später gefragt wird. B vertauscht in
  der Definition die beiden letzten Silben. Tier, Takte, Pause und
  Frage bleiben gleich. Für jede der beiden Fragen kehrt sich diese
  A/B-Zuordnung entsprechend um.
* Die [Runtime](../neural-dialog.md) tauscht für eine einzelne Zelle
  aktuellen und vorigen Wert sowie gegebenenfalls den langsamen Zustand.
  Alle anderen Zellzustände und die Synapsenspuren des jeweiligen
  Empfängers bleiben am Schnitt erhalten. Danach laufen beide Netze
  bis zur ersten Ausgabe weiter.
* Für jeden Fall prüfen wir beide Originale, alle inneren Zellen als
  Gruppe und alle 32 Zellen einzeln, jeweils in beiden Richtungen.
  Die Originale müssen die erste Tokenentscheidung und die Differenz
  der relevanten Logits aus der [unabhängigen Messung](dialog-words-rhythm.md)
  exakt reproduzieren.
* Ein ursprüngliches Paar verlangt den korrekten ersten Zahlenport in A
  und `?` in B. Ein Doppelwechsel verlangt danach `?` in A und eben
  diesen Zahlenport in B. Ein unpassendes drittes Token zählt als Fehler.

| Trainingsfolge und Schnitt | Fälle | Zuvor beide richtig | Mindestens ein Token geändert¹ | Doppelwechsel¹ | Doppelwechsel aller inneren Zellen |
| --- | ---: | ---: | ---: | ---: | ---: |
| Spät, Takt 6 | 1 320 | 289 | 5 | 0 | 1 |
| Spät, Takt 7 | 1 608 | 351 | 4 | 0 | 1 |
| Spät, Takt 8 | 1 512 | 355 | 4 | 0 | 1 |
| Spät, Takt 14 | 888 | 275 | 2 | 0 | 0 |
| Spät, Takt 24 | 336 | 113 | 97 | 23 | 31 |
| Gemischt, alle Schnitte | 1 824 | 40 | 0 | 0 | 0 |

¹ Die jeweils anhand bekannter Wörter ausgewählte Zelle. Die Zahl der
Änderungen bezieht sich auf alle Fälle. Für Doppelwechsel kommen nur
zuvor richtige Paare infrage. Die Auswahl der Fälle variiert mit dem
Schnitt. Das begrenzt Vergleiche zwischen den Zeilen.

Vier der 23 Doppelwechsel durch die Einzelzelle gelingen beim Tausch
der gesamten inneren Gruppe nicht. Der Wechsel mehrerer Zellen
gleichzeitig kann sich anders auswirken als die Summe der einzelnen
Änderungen. Eingriffe können auch Zustände erzeugen, die auf einer
unveränderten Trajektorie nie vorkommen.

## Bleibt dieselbe Zelle für beide Fragen wirksam?

Eine Geschichte kann bei der Frage nach `Kofemi` anders zu bewerten
sein als bei der Frage nach `Komife`. Wir prüfen deshalb auch die
jeweils andere Frage zur selben Definition. Der Unterschied zwischen
Selektivität für ein früheres Muster und der späteren Entscheidung,
ob ein Reiz dazugehört, ist auch Gegenstand einer [Studie zu
visuellem Arbeitsgedächtnis](https://pubmed.ncbi.nlm.nih.gov/8756444/).
Die Aufgaben und Eingriffe hier betreffen den simulierten Graphen.

Von 3 744 vollständigen Vierergruppen waren **391** vor dem Eingriff
richtig. In **keiner** kehrten sich alle vier Entscheidungen wie gefordert
um. Das gilt sowohl für die ausgewählte Zelle als auch für die gesamte
innere Gruppe am jeweiligen Schnitt.

| Lage der Pause bei Zelle 163, Takt 24 | Fälle | Beide richtig | Doppelwechsel | Zuvor ganze Vierergruppe richtig | Danach alle vier passend vertauscht |
| --- | ---: | ---: | ---: | ---: | ---: |
| Vor den beiden Silben | 64 | 0 | 0 | 0 | 0 |
| Zwischen den Silben | 64 | 32 | 5 | 0 | 0 |
| Nach beiden Silben | 64 | 45 | 18 | 17 | 0 |

Die 23 Fälle zeigen eine kausale Beteiligung an einzelnen Entscheidungen.
Die strengere Prüfung gibt keinen Beleg dafür, dass diese Zelle allein
den Inhalt einer beliebigen Namensbindung trägt. Geprüft wurde das erste
Ausgabetoken. Die zweite Stelle mit dem Satzpunkt war hier kein Kriterium.

## Nachvollziehen

~~~sh
cd docs/benchmarks
python3 -B tools/dialog_word_single_cells.py dialog-words/single-cells.json.gz
~~~

Die [Prüfung](tools/dialog_word_single_cells.py) verwendet auch die bekannten
und neuen Aktivitätsmessungen, die isolierten Eingabepulse sowie die
Zeitkontrollen. 34 der 40 Graphen haben mindestens einen qualifizierten
Fall. 7 488 Fälle mal 68 Fortsetzungen ergeben **509 184 Entscheidungen**.
Die Messprozesse brauchten zusammen 425,20 CPU-Sekunden bei 520,76 s
summierter Prozesslaufzeit und einem maximalen RSS von 139 592 KiB.
Für eine neue Messung einen freien Archivnamen im selben Verzeichnis
wählen und `--root PFAD_ZU_SUFFIX_CHECK --binary PFAD_ZU_NEURAL_DIALOG`
ergänzen.
