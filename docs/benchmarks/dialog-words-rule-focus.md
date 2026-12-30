# Frühe Konzentration auf ein Verb

Bei [gleicher Übungsmenge](dialog-words-rule-focus-protocol.md) bringt ein häufiges Anfangsverb zwei zusätzliche Gruppen gegenüber dem gleichmäßigen Wechsel. Für das vorab gesetzte Ziel fehlten zehn weitere und ein zusätzlicher Start mit Vorteil. Die Bedingung `one` erfüllt nur die Voraussetzung von 36 Gruppen auf den zwölf bekannten Anweisungen. Das Ergebnis liefert **keinen verlässlichen Vorteil für ein einziges häufiges Anfangsverb**.

## Stand am Ende der vier Epochen

Je Gruppe muss das Netz für dasselbe neue Wortpaar unter jeder geprüften Anweisung das richtige Wort mit Schlusspunkt erzeugen. Bei zwölf bekannten und vier neuen Anweisungen sind es 16 Entscheidungen. Die vier Startwerte sind dieselben wie im [Vergleich der Unterschiede zwischen Anweisungen](dialog-words-rule-alignment.md).

| Frühe Übung | Zwölf geübt /48 | Vier ungeübt /48 | Alle 16 /48 | Neue Einzelantworten /192 | Alle 16 je Start 16530 bis 16533 |
| --- | ---: | ---: | ---: | ---: | --- |
| Ein Verb mit allen Positionen | 38 | 7 | 6 | 105 | 0, 0, 5, 1 |
| Dasselbe Verb erst später | 31 | 20 | 20 | 140 | 9, 0, 11, 0 |
| Alle vier im Wechsel | 43 | 4 | 4 | 92 | 4, 0, 0, 0 |
| Ein Verb mit nur zwei Positionen | 46 | 2 | 2 | 54 | 0, 0, 0, 2 |
| Beide Verben mit allen Positionen | 19 | 13 | 9 | 126 | 0, 4, 2, 3 |
| Beide Verben mit nur zwei Positionen | 29 | 12 | 12 | 121 | 0, 0, 11, 1 |

Auffällig ist `late`. Bereits in der ersten Epoche stimmen **173 von 192 neuen Einzelantworten**. Die vier ungeübten Anweisungen gelingen gleichzeitig bei 38 Wortpaaren. Gleichzeitig schafft dieses Netz bei keinem der 48 Wortpaare alle zwölf geübten Anweisungen. Nach Epoche zwei bleiben nur zwei Gruppen auf den vier neuen Anweisungen und wieder keine vollständige Gruppe. Die gemeinsame Wertung verhindert, dass eine solche Zwischenphase als stabile Übertragung gilt. Der höchste Endwert von 20 vollständigen Gruppen stammt aus zwei der vier Starts.

Die [Anregung aus dem Spracherwerb](https://pubmed.ncbi.nlm.nih.gov/16246241/) betrifft Kinder und eine andere Aufgabe. Der negative Ausgang im Modell lässt keine Folgerung über diesen Befund zu. Die Zuordnung von Startwert und fehlender Verbfamilie ist hier weiterhin gekoppelt. Der [Folgeversuch](dialog-words-rule-contiguity-protocol.md) variiert beides getrennt.

## Reproduktion

24 CPU-Läufe. Gemessen wurden 4.331,157 CPU-Sekunden im Training, 58,622 für die freien Antworten und 0,842 für die Exporte. Höchster beobachteter Prozess-RSS 89.944 KiB.

~~~sh
python3 -B docs/benchmarks/tools/dialog_word_rule_focus.py docs/benchmarks/dialog-words/rule-focus.json.gz
~~~

[Protokoll](dialog-words-rule-focus-protocol.md) · [Antworten und Aufwand](dialog-words/rule-focus.json.gz) · [Prüfung](tools/dialog_word_rule_focus.py)
