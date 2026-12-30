# Welche Reize stören einen laufenden Vergleich?

**Ein fremder Buchstabe lässt die vollständigen Erfolge hier erhalten.
Eine Wiederholung des zweiten Buchstabens zerstört sie in allen neun
Bedingungen.** Eine unmittelbar folgende zweite Frage erhält durchgehend
`..`. Damit ist die Dauer allein ein unzureichendes Maß für Kontext.

Nachmessung an den 20 eingefrorenen Graphen `wide-r10` aus dem
[Vergleich mit 65 Wartezeiten](dialog-words-delay-full.md). Das
Vorbild für die Trennung von leerer Pause und Zwischenreizen ist ein
[verzögerter visueller Vergleich mit Ablenkung](https://pubmed.ncbi.nlm.nih.gov/8756444/).
Die Rechenaufgabe mit Zeichen prüft keine anatomische Zuordnung.
Die Bedingungen sind explorativ und verwenden dieselben Prüfnamen.

## Ein einzelner Zwischenreiz

Auf `AB?UV` muss das Netz `1.` bei Gleichheit und sonst `2.`
erzeugen. A und B stehen für unterschiedliche Buchstaben eines neuen
Namens. Für jeden der 240 Fälle aus Startwert und erstem Namen müssen
alle zwölf Vergleiche samt Abschluss stimmen. Ein Takt innerhalb
der Pause vor `?` wird durch einen normalen Buchstaben ersetzt.
Früh, mittig und spät beginnen nach 0, N/2 und N−1 stillen Takten.
Die Dauer bis zum Fragezeichen bleibt gleich. Die drei Werte in jeder
Zelle folgen dieser Reihenfolge.

| Gesamtdauer N | Stille | Wiederholung A | Wiederholung B | Alle vier anderen Buchstaben einzeln | Zeichen `&#124;` |
|---|---:|---:|---:|---:|---:|
| 8 | 211 | 0 / 0 / 2 | 0 / 0 / 0 | 211 / 211 / 211 | 22 / 42 / 84 |
| 32 | 195 | 0 / 0 / 1 | 0 / 0 / 0 | 195 / 195 / 195 | 11 / 13 / 68 |
| 64 | 147 | 0 / 0 / 2 | 0 / 0 / 0 | 147 / 147 / 147 | 9 / 10 / 82 |

Bei den vier fremden Buchstaben bestehen jeweils **dieselben Namen**
wie in Stille. Die getrennte Summe über alle vier Bedingungen beträgt
je Position 844, 780 und 588. Das schließt auch einen Ausgleich durch
andere Namen aus. Der zusätzliche senkrechte Strich ist ein vorhandener,
hier ungeübter Port. Bei 64 Takten und später Position bestanden 59
der 82 erfolgreichen Namen auch in Stille. Der Eingriff kann also
Erfolge sowohl schaffen als auch zerstören. Eine Aussage über die
Gleichheit einzelner Logits oder der inneren Zustände folgt daraus nicht.

## Eine zweite Frage nach einer eigenen Antwort

Zuerst stellt der Prüfstand eine von 36 Fragen über geübte Namen,
je 18 Treffer und Umkehrungen. Das Netz erzeugt beide Antwortzeichen
selbst. Der Prüfstand führt die zweite Frage mit demselben Stream
einschließlich dieser beiden Zeichen fort. Jede der 144 ungeübten
Fragen folgt auf jede der 36 Vorgeschichten. Es gibt keine Auswahl
nach Erfolg der ersten Frage. Die zeitgleiche Kontrolle ersetzt die
erste Runde durch neun stille Takte. Zusätzlich liegen 0, 8 oder 64
stille Takte vor der zweiten Frage. Diese drei Abstände ergeben jeweils
dieselben Häufigkeiten.

| Vorgeschichte | Vollständige Antworten richtig | Erzeugte Zeichenfolgen |
|---|---:|---|
| Sofortige erste Frage | 2.753 / 2.880 | 282 × `1.`, 2.525 × `2.`, 72 × `22`, einmal `..` |
| Zeitgleiche Stille | 0 / 2.880 | 288 × `11`, 144 × `12`, 2.448 × `22` |
| Erste Frage mit selbst erzeugter Antwort | 0 / 103.680 | 103.680 × `..` |

Auch bei nur einem stillen Takt vor dem ersten Buchstaben sinkt die
Zahl vollständig bestandener Namen von 189 auf null. Beide Arten von
Vorgeschichte verhindern die Lösung, mit klar verschiedenen Ausgaben.
Trainiert wurde stets ab einem frischen Zustand. Ein eigener Test mit
fortgesetztem Training muss zeigen, ob die Engführung auf einen
bestimmten Start und die Wiederholung der Endmarke erlernbar sind.

## Reproduktion

Pro Graph 10.080 Zeilen mit und ohne Störreiz sowie 31.680 Zeilen mit
und ohne erste Frage. 173,73 CPU-s, maximal 57.540 KiB RSS je Prozess.
Die Messung prüft die Uhr vor jeder Antwort und gleicht die erste
Antwort mit der früheren freien Ausgabe ab. Jeder neue Versuch beginnt
mit einer eigenen ersten Zeile. Nur die zweite trägt `carry`.
Der [Laufzeitpfad](../neural-dialog.md) erlaubt weitere Reize vor dem
Eingriff mit `stimulus=HEX/K` und anschließend K stillen Takten.

~~~sh
cd docs/benchmarks
python3 -B tools/dialog_word_intervening.py dialog-words/intervening.json.gz
python3 -B -m unittest discover -s tools -p 'test_dialog_word_intervening.py'
~~~

[Programm](tools/dialog_word_intervening.py) · [Antworten und Aufwand](dialog-words/intervening.json.gz)
