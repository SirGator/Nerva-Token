# Warum stört die Präzisierung die Python-Antworten?

Bei den [96 Aufgaben mit neuen Namen](dialog-identifier-compound-reference.md) fiel das eingefrorene Modell `mix` nach einem kurzen Vorspann von 61 auf 21 Treffer. Die Zeit allein erklärt diesen Rückgang nur teilweise. **Was die Neuronen am Ende des Vorspanns in die Frage mitnehmen, hat in diesem Versuch den größten Einfluss.**

## Gleiche Dauer, verschiedene Reize

Die folgenden Reize besetzen je 24 Eingabetokens, einschließlich eines abschließenden Leerzeichens. Das entspricht 48 internen Schritten. Der Tokenizer wurde für jede Kombination mit der nachfolgenden Frage auf unveränderte Zerlegung an der Grenze geprüft. Die erste und die zweite Formulierung verwenden dieselben Tokenhäufigkeiten. Zwei Tokenpositionen in den ersten drei Sätzen verwenden jeweils Eingänge, die im Training nie als Eingabe vorkamen.

| Vorspann | Korrekt / 96 | Vierergruppen / 24 | Name stimmt | Operator stimmt | Zahl stimmt |
|---|---:|---:|---:|---:|---:|
| Ohne Vorspann | 61 | 11 | 65 | 95 | 91 |
| Ohne Zuweisung und ohne Markdown. | 21 | 1 | 33 | 50 | 77 |
| Ohne Markdown und ohne Zuweisung. | 24 | 1 | 33 | 57 | 81 |
| Die Wolken ziehen über den Himmel. | 34 | 4 | 35 | 91 | 92 |
| Gib die Antwort auf die folgende Aufgabe. | 52 | 9 | 63 | 77 | 93 |
| 24 Leerzeichen | 52 | 9 | 62 | 80 | 95 |
| 48 Schritte ohne Eingabe | 52 | 9 | 62 | 81 | 95 |

Der Wolkensatz stört vor allem den Namen. Bei der Präzisierung kommt die falsche Operation hinzu. Der Satz über die Aufgabe besteht ausschließlich aus geübten Eingangs-IDs. Dieser Vergleich verändert viele Token zugleich und isoliert daher noch keinen einzelnen Eingang. Nach zwei Schritten ohne äußeren Reiz bleiben 61 Treffer, nach acht Schritten 54 und nach 128 Schritten 53.

## Eingriffe unmittelbar vor der Frage

Alle Eingriffe sind Diagnosen. Die Frage und die komplette freie Antwort laufen danach mit unveränderten Parametern, aktiven Kurzzeitspuren und zwei Schritten pro Token durch. Jeder Start verwendet denselben eingefrorenen Graphen.

| Vorspann | Unverändert | Schreiben während des Vorspanns aus | Spuren löschen | Zellaktivität zurücksetzen und Spuren behalten |
|---|---:|---:|---:|---:|
| Präzisierung | 21 | 20 | 22 | 59 |
| Umgestellt | 24 | 25 | 24 | 58 |
| Wolkensatz | 34 | 35 | 34 | 59 |
| Aufgabenhinweis | 52 | 51 | 51 | 61 |
| Leerzeichen | 52 | 52 | 52 | 61 |

Nach dem Zurücksetzen der Zellaktivität bleiben bei der Präzisierung 93 der 96 Ausgaben gegenüber dem ursprünglichen Durchlauf ohne Vorspann tokenweise identisch. Bei vollständigem Zurücksetzen stimmen alle 96 wieder überein. Das Zurücksetzen betrifft auch lokale Abläufe der Aktivitätsdetektion. Die Beobachtung allein trennt weder einzelne Zellgruppen noch schließt sie eine Funktion der synaptischen Zustände in anderen Aufgaben aus. Ein regulärer Neustart würde auch nützliche Vorgeschichte verlieren.

## Reproduktion

31 Bedingungen mit 2.976 freien Antworten. CUDA-Lauf mit gleichzeitigem Training eines anderen Graphen, 35,878 s Laufzeit, 35,407 CPU-Sekunden und 297.596 KiB Spitzen-RSS. Die Zustandskopie dient nur dem Wiederholen unabhängiger Versuche nach demselben Vorspann. Die Auswertung prüft die Tokenlisten der ursprünglichen und der präzisierten Antworten gegen die beiden getrennten Vergleichsläufe.

~~~sh
d=docs/benchmarks
python3 -B "$d/tools/dialog_identifier_compound_prefix.py" \
  "$d/dialog-lexicon/compound-mix-16464.json.gz" \
  "$d/dialog-lexicon/words-clarified-16464.json.gz" \
  "$d/dialog-lexicon/prefix-mix-16464.json.gz"
~~~

[Messungen](dialog-lexicon/prefix-mix-16464.json.gz) · [Prüfung](tools/dialog_identifier_compound_prefix.py) · [Eingriffe](../../examples/neural_dialog/history.rs)
