# Die Tiere bleiben häufiger erkennbar als ihre Orte

Ohne Zwischensatz wählt NERVA bei **186 von 192** ersten Entscheidungen
ein passendes Verb für eines der beiden Tiere. In **93 Fällen** gehört
es zum erfragten Ort, in **93** zum anderen. Der Anfang der Antwort
hängt hier deutlich von den genannten Tieren ab. Die Ortsangabe der
Nachfrage genügt für eine zuverlässige Zuordnung noch nicht.

## Freie Antworten auf die vollständigen 192 Aufgaben

Wir prüfen pro Start alle 96 Szenen mit beiden Nachfragen. Die
ersten drei Zählspalten zeigen, welchem Tier das erste ausgegebene
Wort entspricht. Gezählt wird immer die tatsächliche Ausgabe aus dem
gesamten 109-Wörter-Vokabular. Die Kategorien für die Auswertung werden
erst danach aus dem Prompt abgeleitet.

| Training | Gefragt | Anderer Ort | Übrige | Zweites Verb richtig | Vollständig | Beide Nachfragen /96 |
|---|---:|---:|---:|---:|---:|---:|
| Ursprüngliche vier Wiederholungen | 24 | 24 | 144 | 29 | 3 | 0 |
| Alle Satzrahmen einmal | 16 | 22 | 154 | 21 | 0 | 0 |
| Vier Reihenfolgen im selben Batch | 17 | 14 | 161 | 16 | 0 | 0 |
| Eingabe beginnt immer am Tor | 16 | 19 | 157 | 13 | 0 | 0 |
| Nachfrage beginnt immer am Tor | 24 | 21 | 147 | 13 | 1 | 0 |
| Beide beginnen am Tor | 27 | 31 | 134 | 33 | 8 | 0 |
| Training ohne Zwischensatz | 75 | 77 | 40 | 33 | 18 | 0 |

Beschränkt man die Auswertung auf die im jeweiligen Training geübten
Reihenfolgen, ergeben sich in den drei eingeschränkten Varianten 0/96,
1/96 und 8/48 vollständige Antworten. Die Verteilung der Satzrahmen
erklärt die ursprüngliche Schwäche also nur unzureichend. Ein Start
erlaubt keine belastbare Schätzung der Streuung.

## Was ändert sich ohne den Zwischensatz?

Wird sowohl beim Lernen als auch bei der Auswertung der Zwischensatz
entfernt, trifft das zweite freie Verb in 63 Fällen das gefragte Tier,
62-mal das andere. 60 Antworten sind vollständig richtig. Bei nur
2 von 96 Szenen stimmen beide Reihenfolgen. Die erste Ausgabe
bevorzugt das zuletzt genannte Tier. Wird danach gefragt, treffen
68 von 96 ersten Verben das Ziel. Bei einer Frage nach dem zuerst
genannten Tier sind es 25 von 96.

Bei vollständigen Texten nach kurzem Training treffen die ersten
Verben 75-mal das gefragte Tier und 77-mal das andere. Deaktivierte
Schreibvorgänge senken diese Zahlen auf 58 und 60. Das verkürzte
Training verändert auch die Anzahl der Ziele und die Menge gelernter
Wörter. Die hohen Gesamtverluste auf vollständigen Texten enthalten
Vorhersagen zu im Training fehlenden Wörtern. Wir trennen diese
Effekte im [nächsten Vergleich](direct-binding-course-protocol.md).

## Reproduktion

Die [sechs zusätzlichen Durchläufe](direct-binding-cross-protocol.md)
verwenden den Entwicklungsstart 14701 und Verbgewicht 8. Zusammen
ergeben sich 1.522,47 Prozesslaufsekunden bei paralleler Ausführung,
maximal 23.952 KiB RSS je Prozess. Kein Lauf qualifiziert sich für
die Auswertung auf den Testpaaren.

~~~bash
python3 -B docs/benchmarks/tools/direct_cross.py
python3 -B docs/benchmarks/tools/direct_cross.py --report docs/benchmarks/direct-binding-cross
~~~

[Verläufe](direct-binding-cross/results.tsv) ·
[Freie Antworten](direct-binding-cross/free.tsv) ·
[Erster Vergleich](direct-binding.md)
