# Was lernt das Netz beim direkten Vergleich zweier Namen?

Vor dem Training. Beim [Eingriff in den ersten erzeugten Namensteil](dialog-identifier-compound-return.md) blieb der ursprüngliche Namensanfang häufig die zweite Ausgabe, auch wenn der erste erzeugte Teil ersetzt wurde. Deshalb üben wir gezielt die Unterscheidung verschiedener Enden bei gleichem Anfang. Der [Vergleich ähnlicher Beispiele beim menschlichen Lernen](https://pubmed.ncbi.nlm.nih.gov/23138567/) dient als Anregung. Die zusätzliche Fehlerfunktion ist eine Intervention im künstlichen Netz.

## Derselbe Graph, dieselben Übungsfragen

Wir übernehmen die 16 Bestandteile, die 24 unbekannten Paare, das Testfeld und Start 16464 aus dem [ersten Versuch](dialog-identifier-compound-protocol.md). Pro Name verwenden wir zwei bekannte Teile und den Unterstrich. Während der Generierung stehen nur die normalen neuronalen Eingänge, Ausgänge und Zustandsübergänge zur Verfügung.

Die 96 ungeordneten Trainingspaare zerfallen in 24 Gruppen. Aus vier Teilen `a, b, c, d` bilden wir `a_c, a_d, b_c, b_d` und alle Umkehrungen. Selbst `a_b` und `c_d` sind Trainingspaare. Jedes der 96 Paare kommt genau einmal als Kombination über die beiden Seiten vor. Jede Gruppe erhält 14 verschiedene Aufgaben aus Operator und Zahl. Alle Kombinationen aus Operator und Zahl erscheinen in vier oder fünf Gruppen. Die Tests enthalten weder eine Trainingsfrage noch einen trainierten Zielausdruck.

Jede Epoche enthält 2.688 zusammengesetzte Namen. In der zweiten Epoche eines Doppelblocks wechselt bei identischer Aufgabe das Satzende zwischen Punkt und keinem Punkt. Für die 5.376 übrigen Beispiele werden in jeder Epoche 2.688 doppelt vorgelegt. Die nächste Epoche verwendet die andere Hälfte doppelt. So erhalten diese Beispiele keinen zusätzlichen Vergleichsterm. Nach zwei Epochen wurde jedes genau zweimal verwendet. Zusammensetzung und Anordnung der gemeinsamen Daten sind bei allen sieben Läufen identisch.

Jeweils 18 Epochen, 4.536 Aktualisierungen, Batchgröße 32, 6.179.670 Übergänge, 999.270 gewöhnliche Antwortziele, 514 Ein- und 514 Ausgangsneuronen. Die Reihenfolge ganzer Batches wechselt je Epoche. Die ersten drei Ausgabetokens werden im Kontrastlauf verglichen. Bei gleicher Ziel-ID fällt kein Zusatzterm an. Daher gibt es genau 24.192 zusätzliche Bewertungen mit Gewicht und Skala eins, alle am jeweils veränderten Namensteil. Vor dem Training prüft der tatsächliche Tokenizer die drei IDs. Die Auswertung zählt die Gewichte je Berichtsintervall nach.

| Lauf | Paarung innerhalb der Batches | Zusatzterm |
|---|---|---|
| `scatter` | Namensaufgaben einzeln über die Batches verteilt | aus |
| `packed` | gleicher erster Teil | aus |
| `second` | wie `packed` | für das Ende |
| `columns` | gleicher zweiter Teil | aus |
| `first` | wie `columns` | für den Anfang |
| `alternate` | Wechsel zwischen beiden Paarungen je Epoche | aus |
| `mixed` | wie `alternate` | für den wechselnden Teil |

Abgesehen von `scatter` enthalten die Batches zu jedem Zeitpunkt dieselben Aufgaben. Die drei Paarungen besitzen eigene Kontrollläufe wegen der beobachteten Empfindlichkeit gegenüber der Reihenfolge. Zum früheren `mix` ändern sich auch die gewählten Zahlen je Name und die Präsentation der gemeinsamen Fälle. Deshalb dienen nur die sieben neuen Läufe dem isolierten Vergleich.

## Entscheidung

Primär vergleichen wir `second` mit `packed` am Ende von Epoche 18. Eine Gruppe erfordert beide Orientierungen und beide Endungen mit dem korrekten Namen, Operator und der richtigen Zahl. Wir verlangen mindestens 96 von 192 vollständigen unbekannten Gruppen, mindestens 20 zusätzliche Gruppen und höchstens 103 verlorene Treffer auf den 2.048 gemeinsamen Programmieraufgaben. Alle drei Bedingungen gelten gleichzeitig. Die Syntaxprüfung führt keine Antworten aus.

Zusätzlich betrachten wir `packed` gegenüber `scatter` sowie `first` und `mixed` jeweils gegenüber ihrer geordneten Kontrolle nach denselben Grenzen. Weitere Satzstellungen, bekannte Namen, Wiederholungsfehler und Epoche 9 dienen der Diagnose. Ein einzelner Start und das bereits bekannte Testfeld erlauben nur die Auswahl einer Folgehypothese.

~~~sh
python3 -B docs/benchmarks/tools/dialog_identifier_compound_blocks.py second.json.gz \
  --train work/second --binary target/release/examples/neural_dialog --arm second
~~~

[Training und Auswertung](tools/dialog_identifier_compound_blocks.py) · [Prüfung der Übungsgruppen und Lerngewichte](tools/test_dialog_identifier_compound_blocks.py)
