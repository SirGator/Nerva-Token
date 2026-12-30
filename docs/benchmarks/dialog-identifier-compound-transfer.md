# Wann wirkt sich der Vorspann über innere Zellen auf eine ganze Antwort aus?

Nach der [Diagnose mit gleich langen Vorspannen](dialog-identifier-compound-prefix.md) haben wir am selben eingefrorenen Netz einzelne Gruppen von Zellzuständen ausgetauscht. Das Ergebnis hängt vom Vorspann und vom Zeitpunkt des Eingriffs ab. Nach der Präzisierung ist die Wirkung auf die Antwort kurz vor der Ausgabe häufiger den inneren Zellen zuzuordnen als direkt nach dem Vorspann. Beim Wolkensatz sehen wir den umgekehrten Verlauf.

## Was bedeutet die Zuordnung?

Wir vergleichen A mit 24 Leerzeichen und B mit einem Satz von genau 24 Tokens. Beide Verläufe erhalten danach dieselbe deutsche Programmierfrage. Zu drei Zeitpunkten gibt es jeweils 16 Fortsetzungen. Eingabezellen, innere Zellen, Ausgabezellen und der übrige Zustand können unabhängig aus A oder B stammen. Zum übrigen Zustand gehören Kurzzeitspuren und lokale Freisetzungshistorien. Ab dem Eingriff erzeugt der Graph jedes Antworttoken selbst. Die beiden unvermischten Antworten müssen an allen drei Zeitpunkten die zuvor aufgezeichneten Tokenfolgen reproduzieren.

Sind A und B unterschiedlich erfolgreich, ordnen wir die Entscheidung nur dann einer Gruppe zu, wenn **alle 16 Kombinationen** der Herkunft dieser Gruppe folgen. Die beiden Spalten mit eindeutiger Zuordnung schließen sich bei solchen Fragen gegenseitig aus. „Gemischt“ bedeutet, dass keine einzelne der vier Gruppen alle Entscheidungen erklärt. Bei keiner Frage genügte allein die Herkunft der Ausgabezellen oder des übrigen Zustands.

| Vorspann B | Zeitpunkt | Erfolg wechselt / 96 | Folgt Eingang | Folgt inneren Zellen | Gemischt |
|---|---|---:|---:|---:|---:|
| Ohne Zuweisung und ohne Markdown. | nach Vorspann | 41 | 4 | 8 | 29 |
| gleich | nach Rechenanweisung | 41 | 5 | 11 | 25 |
| gleich | vor Antwortsignal | 41 | 2 | 27 | 12 |
| Die Wolken ziehen über den Himmel. | nach Vorspann | 24 | 0 | 21 | 3 |
| gleich | nach Rechenanweisung | 24 | 0 | 19 | 5 |
| gleich | vor Antwortsignal | 24 | 0 | 11 | 13 |

Auch bei gleicher Korrektheit können sich die Antworten unterscheiden. Vergleicht man stattdessen sämtliche erzeugten Token-IDs, unterscheiden sich die Endpunkte bei 66 beziehungsweise 46 Aufgaben. Davon folgen bei der Präzisierung 4, 5 und 28 vollständige Ausgaben den inneren Zellen, beim Wolkensatz 32, 31 und 16.

## Grenzen

Die 24 Leerzeichen lösen 52 Aufgaben. Die Präzisierung kostet 36 Treffer und bringt fünf neue, der Wolkensatz kostet 21 und bringt drei. Das ist eine andere Kontrolle als der frische Start ohne zusätzliche Takte. Auch bei sonst gleicher Korrektheit kann eine künstliche Kombination eine Antwort verändern. Ein solcher Eingriff isoliert die Wirkung im untersuchten Netz. Er erklärt weder die vollständige Lernhistorie noch eine einzelne biologische Schaltung.

## Reproduktion

9.216 freie Fortsetzungen auf CUDA, Laufzeit 71,343 s, 71,102 CPU-Sekunden und 299.648 KiB Spitzen-RSS. Ein anderer Trainingslauf nutzte dieselbe GPU. Die Messung verwendet die [Übertragung auf der GPU](https://github.com/SirGator/NERVA/blob/40d006b/docs/research/cell-transfer.md) und die [Generierung ab einem verzweigten Zustand](../neural-dialog.md#zellgruppen-im-gegenversuch). Die Masken sind ausschließlich ein experimenteller Eingriff.

~~~sh
d=docs/benchmarks
python3 -B "$d/tools/dialog_identifier_compound_transfer.py" \
  "$d/dialog-lexicon/compound-mix-16464.json.gz" \
  "$d/dialog-lexicon/prefix-mix-16464.json.gz" \
  "$d/dialog-lexicon/transfer-mix-16464.json.gz"
~~~

[Messungen](dialog-lexicon/transfer-mix-16464.json.gz) · [Prüfung](tools/dialog_identifier_compound_transfer.py)
