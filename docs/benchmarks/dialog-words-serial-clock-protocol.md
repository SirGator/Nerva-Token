# Kann eine kurze Reizpause zwei gleiche Zeichen trennen?

Vorab festgelegt nach den [Fehlern bei Wiederholungen](dialog-words-serial-repeats.md).
Bei zwei unmittelbar aufeinanderfolgenden gleichen Eingaben wird mit
der bisherigen Dauer dasselbe Neuron vier Takte lang ununterbrochen
angeregt. Ein kurzer Reiz mit einem freien Takt könnte die einzelne
Wiederholung unterscheidbarer machen. Auch [Experimente zur seriellen
Wiedergabe bei Menschen](https://pubmed.ncbi.nlm.nih.gov/28375044/)
unterscheiden unmittelbar benachbarte und getrennte Wiederholungen.
Diese Arbeit begründet die Trennung der Bedingungen. Sie liefert keine
Aussage zum Nutzen eines Pausentakts in NERVA.

## Intervention

Die bekannten sechs Starts mit den [gemischten Längen](dialog-words-serial.md)
und mit derselben Anzahl Fragen einschließlich gleichmäßiger
Wiederholungen erhalten je fünf Taktungen. Die Lernpläne beider
Ausgangsbedingungen werden anhand der Dateiprüfsummen kontrolliert.
`held` muss bei allen zwölf Graphen die bisherigen Gewichte aller vier
Zwischenstände exakt reproduzieren. Alle Bedingungen verwenden dieselben
1.500 Updates und die direkte Ein- und Ausgabe.

| Plan | Zeichenreiz in Takten | Freie Takte nach jedem Eingabezeichen einschließlich ? | Freie Takte nach jedem rückgekoppelten Antwortzeichen vor dem nächsten Ziel | Trainingstakte je Lauf |
| --- | ---: | ---: | ---: | ---: |
| `held` | 2 | 0 | 0 | 432.000 |
| `fast` | 1 | 0 | 0 | 216.000 |
| `input` | 1 | 1 | 0 | 342.000 |
| `output` | 1 | 0 | 1 | 306.000 |
| `pulse` | 1 | 1 | 1 | 432.000 |

Das Training umfasst 126.000 Eingabereize und 90.000 rückgekoppelte
Antwortreize. Die letzten Ziele brauchen keinen weiteren Übergang.
Das Netz entwickelt im freien Takt alle Zustände regulär weiter.
Bei `pulse` und `held` ist die Anzahl der neuronalen Schritte gleich,
die gesamte äußere Anregung bei `pulse` ist halbiert. Die vier kurzen
Reizbedingungen variieren beide Pausen unabhängig voneinander.

## Entscheidung

Für beide Datensätze getrennt muss `pulse` gegenüber `held` mindestens
sechs zusätzliche vollständige Gruppen aus 60 neuen Dreiermengen erreichen
und an mindestens vier Starts mehr solcher Gruppen lösen. Bei geübten
Wiederholungen verlangen wir dazu mindestens 54 zusätzliche Treffer
aus 540 Wörtern mit zwei gleichen Zeichen. Für eine unabhängige
Wiederholung eines Plans bleiben die höheren Kriterien für Zuverlässigkeit,
bekannte Dreier und die Mitte aus dem vorigen Versuch bestehen.

Die Inferenz dauert immer fünf Ausgabeschritte unabhängig vom Ziel.
Sie verwendet je dieselben Wartezeiten wie das Training und bekommt keine
zusätzlichen Hinweise auf die Wortlänge oder die Wiederholung.

~~~sh
python3 -B docs/benchmarks/tools/dialog_word_serial_clock.py clock.json.gz \
  --binary target/release/examples/neural_dialog --train clock --jobs 2
~~~

[Ausführung](tools/dialog_word_serial_clock.py) · [Prüfung der Übungszeit](tools/test_dialog_word_serial_clock.py)
