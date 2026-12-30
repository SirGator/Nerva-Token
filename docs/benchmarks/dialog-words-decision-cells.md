# Welche Zellen beeinflussen den Vergleich zweier Namen?

In sechs der 20 Netze mit spätem Üben der Silbenreihenfolge kann der
Tausch aller 32 inneren Zellzustände nach dem Fragezeichen die Antwort
in **beiden** Fragerichtungen umkehren. Bei neuen Namen gelingt das
in **318 von 521** vorher richtig gelösten Vierergruppen. Vor dem
zweiten Namen gelingt es in **keiner** derselben Gruppen. Auch die
nachträgliche Suche unter allen 32 Einzelzellen ergibt keinen
vollständigen Wechsel durch eine einzelne Zelle.

## Aufbau

Die [erste Einzelzellmessung](dialog-words-single-cells.md) fand
Wirkungen auf beide Antwortmöglichkeiten einer Frage. Hier prüfen
wir alle Namenspaare, auch ohne zuvor nachgewiesene Trennschwelle.
Der Vergleich von Mustererhalt und späterer Reaktion auf einen
Vergleichsreiz ist angelehnt an die [Untersuchung von Miller, Erickson
und Desimone](https://pubmed.ncbi.nlm.nih.gov/8756444/). Die Messung
hier betrifft simulierte Zellen in NERVA.

| Definition | Frage nach Kofemi | Frage nach Komife |
| --- | --- | --- |
| Ein Kofemi ist ein Wolf. | 4 | ? |
| Ein Komife ist ein Wolf. | ? | 4 |

Die vollständige Frage lautet etwa `Wie viele Beine hat ein Kofemi?`.
Wir prüfen jeweils die **erste Tokenentscheidung unter allen 67
Ausgaben**. Für Rabe gilt die Zahl 2. Die ungewohnte Schreibweise `?`
ist die gelernte Antwort bei fehlender Definition des gefragten Tiers.
Das Netz sieht pro Durchlauf genau eine Definition und eine Frage.

* Wir verwenden alle 40 eingefrorenen Netze aus der
  [Wiederholung mit neuen Starts](dialog-words-suffix-check.md).
  Je Netz gibt es zwölf Paare von Endsilben in vertauschter Reihenfolge,
  je zwei Anfänge mit bekannten oder neuen Wörtern, zwei Tierarten und
  vier Zeitmuster. Das sind 192 Vierergruppen je Netz und Wortmenge.
  Der zusätzliche stille Takt liegt vor, zwischen oder nach den
  Endsilben der **Definition**, die vierte Bedingung hat keine Pause.
* Vor dem abgefragten Namen bzw. nach dem Fragezeichen tauschen wir
  die inneren Zustände der beiden Definitionen bei jeweils identischer
  Frage. Die beiden Richtungen laufen unabhängig weiter. Wir vergleichen
  alle inneren Zellen gemeinsam und jede Zelle einzeln. Eingabe- und
  Ausgabezellen und Synapsenspuren bleiben am Schnitt unverändert.
  Die beiden Originale müssen mit der [Zeitmessung](dialog-words-rhythm.md)
  in Gewinner und Logitdifferenz übereinstimmen.
* Die vier ursprünglichen Entscheidungen müssen richtig sein. Nach
  dem Tausch müssen alle vier Entscheidungen der jeweils anderen
  Definition entsprechen. Auch ein Wechsel zu einem dritten Token ist
  ein Fehler.

## Ergebnisse auf neuen Namen

| Zeitmuster | Vierergruppen | Vorher richtig | Wechsel vor dem Namen | Wechsel nach dem Fragezeichen |
| --- | ---: | ---: | ---: | ---: |
| Ohne Pause | 960 | 251 | 0 | 145 |
| Pause davor | 960 | 0 | – | – |
| Pause dazwischen | 960 | 100 | 0 | 75 |
| Pause danach | 960 | 170 | 0 | 98 |
| Gesamt | 3 840 | 521 | 0 | 318 |

Die Spalten für Wechsel betreffen den Tausch der gesamten inneren
Gruppe. Die sechs Starts mit erfolgreichen Wechseln waren 16771
(93 von 96), 16775 (93 von 142), 16776 (13 von 65), 16777 (59 von 92),
16779 (45 von 47) und 16784 (15 von 35). Bei Start 16772
waren weitere 44 Gruppen richtig, ohne dass der Tausch genügte. Die Zeitmuster desselben Netzes sind wiederholte Messungen.

Bei bekannten Wörtern ergaben sich **319 von 543** Wechsel nach der
Frage und keiner vor dem Namen. Die durchmischte Trainingsfolge
lieferte bei neuen Wörtern **0 von 3 840** ursprünglich richtige
Vierergruppen und bei bekannten Wörtern eine. Ihr fehlt somit eine
aussagekräftige Grundlage für denselben Vergleich.

## Wirkung einzelner Zellen

Wir wählen pro Netz und Schnitt anhand der bekannten Wörter eine
Zelle. Vorrang hat die Zahl vollständiger Wechsel. Bei Gleichstand
zählen zuerst Gruppen mit allen vier Logitänderungen in die gewünschte
Richtung um jeweils mehr als `0.0001`, danach die Summe der mittleren
Änderungen. Bei weiterem Gleichstand gilt die erste innere Zelle in
der gespeicherten Reihenfolge. Die für die Wahl verwendete Menge
enthält alle 192 bekannten Gruppen.

Auf neuen Wörtern bewegen sich alle vier Differenzen in die passende
Richtung bei **53 von 3 840** Gruppen vor dem Namen und **763 von
3 840** nach der Frage. Dabei zählen auch anfangs falsche Antworten.
Vollständige Wechsel bleiben selbst bei freier Zellenwahl pro Fall aus.

Die [Lean-Schranke](https://github.com/SirGator/NERVA_Math/blob/b841125/docs/context-binding.md)
vergleicht den Abbau der Wechselwirkung von Vorgeschichte und Frage
mit der Summe der Beiträge der einzelnen Zellen. Die Messung prüft
die Schranke an jedem Wechsel. In keinem der 318 Fälle erzwingen die
gemessenen Mindestabstände eine Abweichung von der Summe um mehr als
`0.0001`. Viele kleine Beiträge sind mit dem Ergebnis vereinbar.
Welche Teilmengen ausreichen und ob solche Mischzustände natürlich
auftreten, ist damit offen.

## Nachvollziehen

~~~sh
cd docs/benchmarks
python3 -B tools/dialog_word_decision_cells.py dialog-words/decision-cells.json.gz
~~~

Die [Prüfung](tools/dialog_word_decision_cells.py) nutzt die archivierten
Messungen `suffix-check`, `suffix-check-population-known` und `rhythm`.
Die Erhebung lässt sich mit einem neuen Dateinamen im selben Ordner
sowie `--root PFAD_ZU_SUFFIX_CHECK --binary PFAD_ZU_NEURAL_DIALOG`
wiederholen. Die 40 Netze mit je 1 536 Vergleichen zu je 68
Fortsetzungen ergeben **4 177 920** Entscheidungen. Die Messprozesse
brauchten zusammen 675,85 CPU-Sekunden bei 686,73 s summierter
Prozesslaufzeit und einem maximalen RSS von 267 920 KiB.
