# Lernen zwei aufeinanderfolgende Formulierungen dieselbe Regel?

Vor dem ersten neuen Lauf. [Li und DiCarlo](https://pubmed.ncbi.nlm.nih.gov/18787171/) untersuchten, wie zeitlich verbundene visuelle Erfahrungen die Reaktion von Nervenzellen auf Objekte beeinflussen. [Eine Studie zur erworbenen Äquivalenz](https://pmc.ncbi.nlm.nih.gov/articles/PMC5324609/) untersucht die Übertragung erlernter Beziehungen beim Menschen. Für NERVA leiten wir eine überprüfbare Frage ab. Wirkt sich die zeitliche Nachbarschaft verschiedener Positionswörter bei gleichbleibender Aufgabe auf ungeübte Kombinationen aus? Die Taktung und die Sprachaufgabe sind eigene Versuchsentscheidungen.

## Zwei verschiedene Lücken pro Netzstart

Im [vorigen Versuch](dialog-words-rule-alignment.md) hing vom Startwert ab, welche Anweisungen fehlten. Hier trainieren wir bei **jedem** der vier Starts 16530 bis 16533 auf beiden Aufteilungen. Die beiden getrennten Graphen pro Start erhalten dieselben Wortpaare und dieselbe feste Zuordnung der 86 Eingangs- und 86 Ausgabeneuronen.

* Bei `direct` fehlen je zwei Kombinationen mit „Nenne“ und „Zeige“. „Streiche“ und „Überspringe“ kommen mit allen vier Positionswörtern vor.
* Bei `omit` fehlen je zwei Kombinationen mit „Streiche“ und „Überspringe“. „Nenne“ und „Zeige“ kommen mit allen vier Positionswörtern vor.

Zum Beispiel kann für ein vollständig geübtes Verb auf „Nenne das erste Wort. Berg Zug?“ eine zweite Aufgabe mit „Nenne das vordere Wort. Wald Haus?“ folgen. Ihre Inhaltswörter sind immer von denen der ersten Aufgabe verschieden. Der richtige Name kann daher nie aus der vorigen Antwort übernommen werden. Verben mit nur zwei geübten Positionswörtern wiederholen in allen Fällen das Positionswort.

## Gleiche Übungen und anderer Zeitverlauf

Die ersten 16 Updates enthalten die acht in beiden Aufteilungen geübten Anweisungen. Die folgenden 1.024 Updates enthalten die Intervention. Die letzten 1.120 Updates sind wieder Einzelanfragen und innerhalb jeder Aufteilung identisch. Bei den vollständig geübten Verben ändern wir **nur** das Positionswort der zweiten Frage. Der Austausch betrifft 6.144 von 12.288 Folgefragen.

| Plan | Netzwerk zwischen den beiden Aufgaben | Zweites Positionswort |
| --- | --- | --- |
| `linked-repeat` | läuft weiter | gleich |
| `linked-same` | läuft weiter | anderes Wort für dieselbe Position |
| `linked-switch` | läuft weiter | anderes Wort für die andere Position |
| `single-repeat` | getrennte Verläufe | gleich |
| `single-same` | getrennte Verläufe | anderes Wort für dieselbe Position |

Jeder Batch enthält in allen fünf Plänen exakt dieselben 24 Aufgaben mit denselben Paaren im zusätzlichen Vergleich. Zwischen `repeat` und `same` bleibt auch jede Zielantwort an derselben Stelle. Ob zwei vollständige Aufgaben zusammengehören, wird allein beim Zusammenstellen der Übungen verwendet. Die Vorhersage im Test beginnt für jede Aufgabe aus Ruhe und erhält eine einzige vollständige Anfrage. Weder Synonymtabellen noch Positionskennzeichen werden in die laufende Netzwerkausführung eingespeist.

Die drei Phasen verwenden dieselben Lernparameter wie der vorherige Versuch. Pro Graph 51.840 Fragen, 103.680 gewöhnliche und 19.440 zusätzliche Gewichtseinheiten auf dem ersten Antworttoken. 725.760 Übergänge bei Einzelanfragen und 738.048 mit den zusätzlichen Übergängen vom letzten Antworttoken zum nächsten Reiz. Die längeren Folgen ändern die zeitliche Rückwärtsberechnung. Deshalb vergleichen wir den Effekt des Wortwechsels sowohl mit als auch ohne zeitliche Verbindung.

## Vorab festgelegte Entscheidung

Eine Gruppe verlangt für ein neues gerichtetes Wortpaar alle 16 Antworten einschließlich Schlusspunkt. Bei jeder der beiden Aufteilungen sind zwölf Anweisungen geübt und vier ungeübt. Vier Starts mit je zwölf Paaren und zwei Aufteilungen ergeben 96 Gruppen pro Bedingung. Die beiden Aufteilungen desselben Starts werden für die Zählung der Gewinne zusammengefasst.

Für `linked-same` am Ende gelten alle folgenden Bedingungen gemeinsam.

1. Mindestens 64 von 96 vollständige Gruppen und mindestens 80 mit allen zwölf geübten Anweisungen.
2. Mindestens 20 vollständige Gruppen mehr als bei `linked-repeat` und ein strikter Vorteil in mindestens drei der vier Starts.
3. Der Gewinn über `linked-repeat` ist um mindestens 16 Gruppen größer als der entsprechende Gewinn von `single-same` über `single-repeat`.
4. Mindestens zwölf vollständige Gruppen mehr als bei `linked-switch`.

Die Kriterien testen einen Nutzen gleichbedeutender zeitlicher Abfolgen. Ein Nutzen der Verknüpfung allein würde dafür nicht ausreichen. Die vier bekannten Entwicklungsstarts liefern einen Pilotversuch.

~~~sh
python3 -B docs/benchmarks/tools/dialog_word_rule_contiguity.py work/rule-contiguity.json.gz \
  --train work/rule-contiguity --binary target/release/examples/neural_dialog --jobs 4
~~~

[Ausführung und Prüfung](tools/dialog_word_rule_contiguity.py) · [Kontrolltests](tools/test_dialog_word_rule_contiguity.py)
