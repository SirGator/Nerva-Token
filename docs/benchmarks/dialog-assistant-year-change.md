# Die Zahl verändert das Netz, aber oft gewinnt die falsche Stelle

Beim Tausch der ersten Ziffer `1` gegen `2` verschiebt sich die
Präferenz des Hauptnetzes in **allen neun neuen Sätzen** in die
richtige Richtung. In sieben Fällen liegt die verlangte Ziffer
jeweils vor der Alternative. **In keinem dieser neun Paare gewinnt
beide Male die richtige Ziffer gegen alle Ausgabeneuronen.**
Gefordert waren [mindestens sechs](dialog-assistant-year-change-protocol.md).

## Was beim Wechsel der ersten Ziffer passiert

Wir verändern nur die Jahreszahl im vorgelegten Satz. In allen
140 Vergleichen bleibt die Tokenzahl gleich und genau eine
Eingabeaktivierung wird ausgetauscht. Es handelt sich um künstliche
Textänderungen. Die neun neuen Sätze gehören zur
[deutschen Entwicklungsprüfung](dialog-assistant-reading-steps.md).
Die übrigen 26 Originale wurden beim Training gezeigt. Pro Satz
gibt es vier Änderungen, hier zunächst der Wechsel an erster Stelle.

| Graph | Original richtig / 9 | Änderung richtig / 9 | Gewinner wechselt | Präferenz verschiebt sich richtig | Beide vor Alternative | Beide ganz vorn |
|---|---:|---:|---:|---:|---:|---:|
| [`all`](dialog-assistant/year-change-all-17034.json.gz) | 9 | 0 | 8 | 9 | 7 | 0 |
| [`fixed`](dialog-assistant/year-change-fixed-17034.json.gz) | 6 | 0 | 6 | 9 | 2 | 0 |
| [`oja`](dialog-assistant/year-change-oja-17034.json.gz) | 9 | 2 | 8 | 9 | 8 | 2 |
| [`structure`](dialog-assistant/year-change-structure-17034.json.gz) | 8 | 0 | 7 | 9 | 8 | 0 |

In acht neuen Sätzen nennt `all` nach der Änderung die **zweite**
Ziffer als erste. So gewinnt bei `2907` das Neuron für `9` und
bei `2837` das für `8`. Diese Auswertung ist nachträglich. Sie
motiviert eine [Vertauschung bei gleichen Ziffern](dialog-assistant-year-order-protocol.md).
In den anderen Graphen stimmt die Ausgabe nach dem Wechsel siebenmal
(`fixed`), einmal (`oja`) und viermal (`structure`) mit der zweiten
Ziffer überein.

## Andere Positionen im Hauptgraphen

Bis zur geänderten Stelle geben wir den gemeinsamen, korrekten
Antwortanfang vor. Bei Position eins gibt es keine Vorgabe. Die
letzte Spalte zählt, wie oft dieser Anfang bei beiden Eingaben
ohne Hilfe entsteht. Alle Angaben sind Anzahlen von Satzpaaren.

| Satz | Ziffer | Präferenz verschiebt sich richtig | Beide vor Alternative | Beide ganz vorn | Anfang frei erreicht |
|---|---:|---:|---:|---:|---:|
| Geübt / 26 | 1 | 25 | 14 | 3 | 26 |
| Geübt / 26 | 2 | 26 | 16 | 0 | 22 |
| Geübt / 26 | 3 | 26 | 18 | 0 | 0 |
| Geübt / 26 | 4 | 26 | 19 | 0 | 0 |
| Neu / 9 | 1 | 9 | 7 | 0 | 9 |
| Neu / 9 | 2 | 8 | 7 | 0 | 9 |
| Neu / 9 | 3 | 9 | 4 | 0 | 0 |
| Neu / 9 | 4 | 7 | 5 | 0 | 0 |

Bei der freien Erzeugung sind in keinem der vier Graphen beide
Jahreszahlen eines Paars vollständig richtig. Die positive
Verschiebung könnte schon dadurch entstehen, dass jede gelesene
Ziffer das eigene Ausgabeneuron stärkt. Ein Nachweis für die
richtige Reihenfolge steht aus.

## Reproduktion

Die direkten GPU-Proben und freien Antworten dauerten zusammen
55,27 Sekunden bei 55,06 CPU-Sekunden. Maximaler Prozessspeicher
307.840 KiB. Der GPU-Speicher wurde für diesen Eingriff nicht
separat erfasst. [Auswertung](tools/dialog_assistant_year_change.py)
und [Tests](tools/test_dialog_assistant_year_change.py) kontrollieren
unter anderem die gemeinsamen Antwortanfänge und die unveränderten
Kontrollantworten.

~~~sh
d=docs/benchmarks
python3 -B "$d/tools/dialog_assistant_year_change.py" "$d/dialog-assistant" --data "$GERMANQUAD"
~~~
