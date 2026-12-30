# Wie gut versteht NERVA den Namen mitten im Satz?

Auf [96 vorab festgelegten deutschen Programmieranfragen](dialog-identifier-compound-stream-check-protocol.md) treffen beide NERVA-Pilotnetze keinen einzigen der geforderten Namen. Alle 192 Antworten enden regulär. **Keine enthält einen Unterstrich.** Das lokale [Qwen3.8-27B Q4_K_M](https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF/tree/04022f64f79dd60cc01a1916a0021683f6bf5a06) erzeugt 91 richtige Ausdrücke. Der Vergleich misst den praktischen Transfer auf eine eng umrissene Aufgabe. Trainingsumfang, Vorwissen und Rechenaufwand der Modelle unterscheiden sich.

> Bitte nur einen Python-Ausdruck, ohne Zuweisung und ohne Markdown. Wie teile ich preis_gesamt durch 3 mit Abrundung auf eine ganze Zahl?

Erwartet wird `preis_gesamt // 3`. Das einzeln trainierte Netz antwortet `k // 3`. Der Operator und die Zahl stimmen. Das paarweise trainierte Netz schreibt `p%%33`. Qwen gibt `int(preis_gesamt / 3)` aus. Schon bei einem Wert von −1 würde die Umwandlung in eine ganze Zahl zur Null hin abschneiden, während die geforderte Ganzzahldivision −1 ergibt.

## Einzelne Bestandteile und komplette Ausdrücke

| Modell | Im erlaubten Syntaxbereich | Name | Operator | Zahl | Alles mit Stopp /96 | Ganze Gruppen /24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NERVA `mix` | 55 | 0 | 52 | 51 | 0 | 0 |
| NERVA `stream` | 32 | 0 | 23 | 30 | 0 | 0 |
| Qwen | 92 | 91 | 92 | 92 | 91 | 21 |

Die Spalten für einzelne Bestandteile zählen Treffer in den syntaktisch zulässigen Antworten, jeweils über alle 96 Fälle. Die Prüfung wertet den Syntaxbaum aus, ohne den Ausdruck auszuführen. Jede der 24 Gruppen verlangt beide Reihenfolgen der Namensbestandteile und beide Satzformen. Qwen löst 46 der 48 Fragen und 45 der 48 Aufforderungen. In zwei Fällen verwendet es die oben gezeigte Umwandlung, zweimal vergleicht es die Länge der Variable mit der Zahl und einmal fehlt `_n` bei `i_n`. 88 Antworten stimmen Zeichen für Zeichen mit der Vorlage überein.

Die Testdaten variieren Einleitung, Stellung des Namens, Wortwahl und Zahlen gleichzeitig. Es sind neue Kombinationen aus bekannten Bestandteilen. Die [getrennten Eingriffe in die Einleitung](dialog-identifier-compound-cues.md) und [beide letzten Reize](dialog-identifier-compound-letters.md) prüfen gezielter, wovon das Ausgabeformat abhängt.

## Dieselben Pilotnetze im fortlaufenden Gespräch

Hier verwenden wir die **vertraute Formulierung** der 96 Aufgaben aus dem [früheren Vergleich](dialog-identifier-compound-reference.md). Die Reihenfolge wurde vorab festgelegt. In jedem Gespräch kommen alle acht Operatoren einmal vor. Jede Antwort wird vom Netz selbst generiert und beeinflusst den Folgezustand. Nur zu Beginn eines neuen Gesprächs werden die Zustände zurückgesetzt.

| Übung im Training | Einzeln /96 | Treffer von der ersten bis zur achten Position, je /12 | Summe /96 | Alle acht /12 |
| --- | ---: | --- | ---: | ---: |
| Einzelaufgaben | 61 | 8, 0, 0, 0, 0, 0, 0, 0 | 8 | 0 |
| Je zwei verbunden | 70 | 8, 5, 12, 8, 8, 8, 9, 7 | 65 | 0 |

Alle ersten Antworten stimmen mit dem Einzeltest überein. Das zweite Netz bearbeitet deutlich mehr Folgefragen korrekt. Es schafft kein ganzes Gespräch fehlerfrei. Beide Netze verwenden denselben Entwicklungsstart 16464. [Sechs neue Startpaare](dialog-identifier-compound-stream-check-protocol.md) sind getrennt für die Wiederholung vorgesehen.

## Aufwand und Kontrolle

Die beiden zusätzlichen GPU-Prüfungen je NERVA-Netz umfassen 576 Einzelantworten einschließlich der fünf früheren Fassungen und 96 Gesprächsantworten. Zusammen benötigten sie 10,54 bzw. 10,36 s Laufzeit, 10,51 bzw. 10,32 CPU-Sekunden und maximal 299.468 bzw. 299.728 KiB Prozess-RSS. Die [Trainingsläufe](dialog-identifier-compound.md) wurden wiederverwendet. Der [lokale Qwen-Lauf](assistant-reference.md) mit 96 Antworten benötigte 515,86 s, 4.685,87 CPU-Sekunden und 29.592.976 KiB Spitzen-RSS. Diese Messungen sind wegen der verschiedenen Aufgabenmengen, Geräte und parallelen Last kein Durchsatzvergleich.

~~~sh
d=docs/benchmarks
python3 -B "$d/tools/dialog_identifier_compound_stream_check.py" "$d/dialog-lexicon" --pilot-only
python3 -B "$d/tools/dialog_identifier_compound_transfer_language.py" "$d/dialog-lexicon/words-natural-qwen.json.gz"
~~~

[Einzelübung](dialog-lexicon/stream-check-mix-16464.json.gz) · [Paarübung](dialog-lexicon/stream-check-stream-16464.json.gz) · [Qwen](dialog-lexicon/words-natural-qwen.json.gz) · [Reproduktion](dialog-identifier-compound-stream-check-protocol.md)
