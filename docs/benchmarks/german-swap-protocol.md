# Wirkt die Reihenfolge der Ziffern auf die Antwort?

Wir untersuchen eingefrorene direkte Graphen aus vier bisherigen
Versuchen. Dieselbe Ziffernmenge kann zwei unterschiedliche
Antworten verlangen. Der Versuch vereinfacht die Aufgabe so weit,
dass keine Auswahl zwischen mehreren Jahren mehr erforderlich ist.

## Vor der Auswertung

Die ersten 45 verschiedenen Absätze in der festgelegten Reihenfolge
der [Entwicklungsfragen](german-years-protocol.md) erhalten je eine
Frage ohne zusätzliche Jahresangabe. Ausgangsmaterial ist
[GermanQuAD](https://huggingface.co/datasets/deepset/germanquad)
von [Möller, Risch und Pietsch](https://arxiv.org/abs/2104.12741)
unter [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Wir ersetzen alle Jahreszahlen zwischen 1000 und 2099 im Absatz
durch ein und dieselbe künstliche Zahl `19xy`. Die zweite Version
vertauscht x und y an jeder Fundstelle. Die veränderten Texte
können sachlich falsch oder widersprüchlich sein. Wir prüfen die
Folge der Ziffern, kein historisches Wissen.

Alle 45 Kombinationen zweier verschiedener Ziffern kommen je
einmal in beiden Richtungen vor. Jede Ziffer steht neunmal an
jeder der beiden Positionen. Der [Generator](tools/german_year_swap.py)
prüft die Prüfsumme über alle 360 vollständigen Eingaben und Ziele.
Er erzwingt identische Tokenanzahl für beide Versionen des Paars.

| Rahmen | Welche Information steht vor der Antwort? |
|---|---|
| `end` | Kurze Anweisung, direkt danach die Zahl |
| `question` | Kurzer Satz und immer dieselbe Frage |
| `reader` | Kurzer Satz und die tatsächliche Entwicklungsfrage mit vollständiger Anweisung |
| `article` | Vollständiger veränderter Absatz und dieselbe Entwicklungsfrage mit Anweisung |

Die ersten beiden Formulierungen sind aus [Kopierübungen](dialog-year-copy.md)
bekannt, mit 18 von 90 dort zurückgehaltenen Zahlen. Im
[Stufenversuch](german-lessons-protocol.md) konnten diese Zahlen
zusätzlich in Trainingsabsätzen vorkommen. Unterschiedliche
Zerlegungen, Gewichtungen, Dauer und Startgraphen verhindern eine
eindeutige Zuordnung von Unterschieden zwischen Trainingsläufen.

## Messgrößen

Primär muss der Graph beide Zahlen frei erzeugen und innerhalb von
16 Ausgabetokens stoppen. Äußere Leerzeichen bleiben unberücksichtigt.
Als Hinweis auf stabilen Transfer setzen wir je Graph vorab mindestens
23 von 45 vollständig gelöste Paare in **beiden** Rahmen `reader`
und `article` fest. Änderungen des Ausgabetexts, einzelne Treffer
und korrekte Form zählen zusätzlich.

Eine zweite Messung gibt nach der Eingabe die gemeinsamen Ziffern
`19` vor. Es seien `d₁` und `d₂` jeweils der Logit der richtigen
dritten Ziffer minus dem der vertauschten Alternative. Die halbe
Summe misst die gerichtete Änderung. Ein konstanter Vorzug für
eine bestimmte Ziffer hebt sich heraus. Beträge bis 0,0001 zählen als
unentschieden. Für korrekte Bevorzugung beider Ziele müssen beide
Differenzen strikt positiv sein. Noch strenger ist der jeweils erste
Rang im gesamten Vokabular.

Wir vergleichen die [vier Eingriffe](dialog-contrast.md) am Ende
der Frage vor Beginn der Antwort. Bei kompletter Rücksetzung muss
die gerichtete Änderung exakt null betragen. Die anderen Bedingungen
erhalten den vollständigen Zustand, entfernen nur synaptische Spuren
oder setzen die Zellaktivität einschließlich der Schreibbereitschaft
zurück. Die 95 regulären Testfragen bleiben hierbei unangetastet.

~~~sh
py="$GERMANQUAD/.venv/bin/python"
tool=docs/benchmarks/tools/german_year_swap.py
"$py" -B "$tool" /tmp/swap-adam.json.gz --label adam \
  --data "$GERMANQUAD" --checkpoint "$YEARS"/adam/12*.nvt
python3 -B "$tool" /tmp/swap-adam.json.gz
~~~

Analog für `lessons-mixed` und `lessons-staged` nach 16 Epochen
sowie `order-mixed-16461` nach 48 Epochen aus dem
[Reihenfolgevergleich](dialog-year-order.md).
