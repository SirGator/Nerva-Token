# Was bewirkt kontinuierliches Schreiben während einer Antwort?

Wenn der [gemeinsam trainierte Graph](dialog-assistant-joint.md)
ab der ersten Eingabe keine neue Spur mehr schreiben kann, ändern
sich bei `all` **110 von 1.536 freien Antworten**. 14 richtige
Antworten gehen verloren, sechs kommen hinzu. Der Nettoverlust von
acht verfehlt das [vorab festgelegte Ziel](dialog-assistant-traces-protocol.md)
von 32. Auch die zweite Bedingung scheitert. Nur eines der drei
anderen Netze verliert netto Treffer.

## Geänderte Schreibstärke ab dem ersten Reiz

Jeweils beide Formulierungen der 768 Aufgaben. Ein veränderter
Ausgabeverlauf zählt auch dann, wenn die neue und alte Antwort beide
falsch sind. Die Halbierung und das Abschalten werden mit derselben
ursprünglichen Antwort verglichen.

| Graph | Schreiben | Treffer /1.536 | Verändert | Verloren | Gewonnen | Verlust netto |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `fixed` | 0,325 | 502 | 97 | 5 | 2 | 3 |
| `fixed` | 0 | 509 | 174 | 6 | 10 | −4 |
| `oja` | 0,325 | 567 | 30 | 10 | 7 | 3 |
| `oja` | 0 | 564 | 47 | 15 | 9 | 6 |
| `structure` | 0,325 | 493 | 69 | 5 | 2 | 3 |
| `structure` | 0 | 498 | 108 | 7 | 9 | −2 |
| `all` | 0,325 | 510 | 69 | 8 | 3 | 5 |
| `all` | 0 | 507 | 110 | 14 | 6 | 8 |

Der explizite Kontrollwert 0,65 reproduziert bei allen vier Graphen
alle 2.720 gespeicherten Tokenfolgen pro Netz einschließlich der
Übungsfragen, neuen Namen und Textstellen. Die zusätzliche ältere
Prüfung mit 66 Anfragen je Graph wird ebenfalls exakt reproduziert.
Die Zahl voll gelöster Achtergruppen ändert sich bei keinem Eingriff.
Keine der 64 Textfragen gelingt einem der zwölf Läufe.

## Was wir daraus ableiten können

Das Ergebnis passt zum [Löschen nach der Frage](dialog-assistant-signal.md).
Die bereits aktive Zellpopulation trägt in diesen Netzen einen großen
Teil der beobachtbaren Entscheidung. Die Eingriffe verändern nur die
Inferenz. Die Spuren waren beim Training aller vier Varianten aktiv.
Die Messung lässt offen, wie ein von Anfang an ohne Spuren trainiertes
Netz abschneiden würde. Außerdem ist der mögliche Verlust bei einer
Teilaufgabe mit null Treffern von vornherein null. Häufigere oder
längere echte Kontextabhängigkeiten bleiben eine eigene Frage.

| Archiv aller drei Stärken | Laufzeit s | CPU s | Maximaler Prozessspeicher KiB |
| --- | ---: | ---: | ---: |
| [`fixed`](dialog-assistant/traces-fixed-17034.json.gz) | 72,07 | 67,35 | 305.840 |
| [`oja`](dialog-assistant/traces-oja-17034.json.gz) | 57,05 | 53,43 | 307.912 |
| [`structure`](dialog-assistant/traces-structure-17034.json.gz) | 79,91 | 79,56 | 308.036 |
| [`all`](dialog-assistant/traces-all-17034.json.gz) | 72,84 | 70,38 | 308.132 |

~~~sh
d=docs/benchmarks
python3 -B "$d/tools/dialog_assistant_traces.py" "$d/dialog-assistant" --data "$GERMANQUAD"
~~~

[Auswertung](tools/dialog_assistant_traces.py) · [Tests](tools/test_dialog_assistant_traces.py)
