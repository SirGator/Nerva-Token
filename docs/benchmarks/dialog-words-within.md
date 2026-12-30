# Wann innerhalb eines Updates soll die Zeit variieren?

Bei einer Pause im erfragten Namen verbessert das Mischen innerhalb
des Updates die Zahl stabiler Paare von 43 auf 70. Bei einer
leicht verschobenen Pause sinkt sie von 56 auf 16. **Keine Variante
erhält ein einziges Paar gleichzeitig über alle sieben Zeitlagen.**

## Vergleich der Trainingsdaten

Die [Definition](dialog-words-local-gaps.md) und die
[Frage](dialog-words-question-time.md) wurden zuvor mit einem
Zeitplan je Update geübt. Hier erhalten einzelne Zeilen im Batch
jeweils andere Zeitlagen. Über jeden vollständigen Block tritt
jede Zeitlage pro Platz im Batch gleich oft auf. Die Abfolge der
Fragen, Wörter, Vokabulare und Antworten bleibt dabei gleich. Die
genaue Zuordnung einzelner Verzögerungen zu einzelnen Fragen kann
sich ändern. Der Vergleich hält die Randhäufigkeiten konstant.

Die Tabelle zählt für jeden Plan zuerst den früheren Wert mit einer
Zeitlage pro Update und dann den Wert mit gemischten Zeitlagen.
Für ein Paar muss das **erste Zeichen** auf dieselbe Frage sowohl bei
passender als auch bei vertauschter Definition stimmen. Für „Geübt“
muss dies bei allen im jeweiligen Plan geübten Zeitlagen gleichzeitig
gelingen. „Beide Fragen“ verlangt zusätzlich das gleiche Ergebnis für
den anderen Namen des Paars, insgesamt vier Entscheidungen pro Zeitlage.

| Plan | Zusatztakte im Training | Ohne Pause /288 | Geübt /288 | Beide Fragen geübt /144 |
|---|---:|---:|---:|---:|
| g012-late | 30.528 | 60 → 13 | 50 → 2 | 17 → 0 |
| g345-late | 45.792 | 32 → 46 | 93 → 86 | 39 → 40 |
| g035-late | 30.528 | 1 → 0 | 0 → 0 | 0 → 0 |
| g0345-late | 34.344 | 11 → 34 | 0 → 1 | 0 → 0 |
| inside | 30.528 | 49 → 106 | 43 → 70 | 19 → 30 |
| stop | 30.528 | 67 → 18 | 56 → 16 | 24 → 3 |
| after | 30.528 | 33 → 43 | 19 → 43 | 1 → 19 |
| both-end | 30.528 | 1 → 3 | 0 → 0 | 0 → 0 |
| both | 30.528 | 4 → 2 | 0 → 0 | 0 → 0 |
| all | 61.056 | 1 → 0 | 0 → 0 | 0 → 0 |

Die Ziffern in `g` zählen Tokens ab Anfang der Definition.
Null bezeichnet die reguläre Zeit. In `g345-late` ist immer ein
Takt zusätzlich enthalten. Verlangt man auch den ursprünglichen
Ablauf, bleiben dort 20 bzw. 34 Paare. Über alle sechs Anfänge
0 bis 5 sind es 17 bzw. 32. `inside` übt 0, −3, −2 und `stop`
übt 0, −1, −2 ab Ende der Frage. `after` übt 0, 5 und −1.
Die letzten drei Varianten kombinieren Pausen bei beiden Namen.
Die gemeinsame Prüfung enthält die reguläre Zeit und je einen
Leertakt vor, zwischen oder nach den beiden Endsilben in Definition
oder Frage. Über diese sieben Zeitlagen gelingen auch bei den
früheren Kontrollen null Paare.

## Kontrolle und Aufwand

Je drei Starts 16530–16532, 166 Neuronen, 3.801 Synapsen,
91.584 Aufgaben, 183.168 Zielzeichen in 3.816 Updates. Beginn der
Zeitvariation bei Update 1.909, für `all` bereits bei Update 1.
Bei spätem Beginn müssen die Prüfsummen und alle Antworten der
beiden ersten Epochen mit der früheren Variante übereinstimmen.

Für die 30 neuen Graphen zusammen 5.831,83 CPU-s Training, 554,92
CPU-s freie Antworten, 0,76 CPU-s Einfrieren sowie 41,34 und 18,55
CPU-s für die zusätzlichen Zeitprüfungen. Höchster RSS je Prozess
207.052 KiB. Ergänzung der drei Zeitlagen bei den früheren lokalen
Pausen 35,46 CPU-s, 152.216 KiB. Ergebnisse der festen Prüfwelten,
keine unabhängige Bestätigung.

~~~sh
cd docs/benchmarks
python3 -B tools/dialog_word_within.py dialog-words/within.json.gz
for name in local-gaps question-time within
do
    d=dialog-words/$name
    python3 -B tools/dialog_word_breaks.py "$d.json.gz" "$d-rhythm.json.gz" "$d-extra.json.gz"
done
~~~

[Programm](tools/dialog_word_within.py) · [Antworten](dialog-words/within.json.gz) · [Zeitlagen](dialog-words/within-rhythm.json.gz) · [Zusatzprüfung](dialog-words/within-extra.json.gz)
