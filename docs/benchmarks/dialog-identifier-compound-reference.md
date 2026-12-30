# Wie robust sind die Antworten auf eine zusätzliche Anweisung?

Auf [96 vorher festgelegten deutschen Programmierfragen](dialog-identifier-compound-protocol.md) generiert NERVA `mix` 61 korrekte Python-Ausdrücke. Die lokale [Qwen3.8-27B-Referenz in Q4_K_M](https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF/tree/04022f64f79dd60cc01a1916a0021683f6bf5a06) erreicht 72. Die Fehler haben unterschiedliche Ursachen. Bei NERVA scheitert oft der Variablenname. Qwen macht aus einigen Ausdrücken Zuweisungen.

| Eingabe | Richtige Ausdrücke / 96 | Ohne Schlusspunkt / 48 | Mit Schlusspunkt / 48 | Vollständige Gruppen / 24 |
|---|---:|---:|---:|---:|
| NERVA, ursprünglich | 61 | 32 | 29 | 11 |
| Qwen, ursprünglich | 72 | 36 | 36 | 18 |
| NERVA, präzisiert | 21 | 12 | 9 | 1 |
| Qwen, präzisiert | 88 | 45 | 43 | 21 |

Jede Gruppe verlangt beide Orientierungen eines neuen zusammengesetzten Namens, jeweils mit und ohne Schlusspunkt. Pro Operator sind es zwölf Fragen. Die Prüfung kontrolliert die Syntax, den Namen, den Operator und die Zahl, ohne Modellantworten auszuführen. Beide Modelle durften bis zu 32 eigene Tokens erzeugen. Das entspricht je nach Tokenizer unterschiedlichen Textlängen. Alle Antworten endeten mit dem jeweiligen Stoppzeichen.

## Was an der ursprünglichen Frage schwierig ist

> Erhöhe den Wert um 3. Nur den Python-Ausdruck. Die Variable heißt preis_gesamt

Erwartet wird `preis_gesamt + 3`. Die erste Qwen-Antwort schreibt `preis_gesamt += 3` zwischen zwei Backticks. Die übrigen 23 Fehler sind ebenfalls Zuweisungen mit `+=` oder `-=`. Darin stimmen jeweils Name, Operation und Zahl. Bei den übrigen sechs Operationen stimmen alle 72 Ausdrücke. Das erlaubte nachträgliche Entfernen von Markdown allein hätte keinen der beiden Gesamtwerte geändert.

NERVA erzeugt 95 syntaktisch passende Ausdrücke. Davon enthalten 65 den richtigen Namen, 95 die richtige Operation und 91 die richtige Zahl. Bei 27 Ausgaben wiederholt sich ein Namensteil. Beide Modelle lösen 47 Fragen, NERVA allein 14 und Qwen allein 25. Die für NERVA günstigen Einzelvergleiche betreffen ausnahmslos Addition und Subtraktion.

## Geänderte Frage nach Einsicht in die Fehler

Wir stellen beiden eingefrorenen Modellen dieselben Aufgaben mit dem Vorspann „Ohne Zuweisung und ohne Markdown. “. Diese zusätzliche Messung ist explorativ. Das ursprüngliche Ergebnis bleibt bestehen.

* Qwen löst 16 weitere Aufgaben und verliert keine. Acht Antworten bleiben Zuweisungen.
* NERVA verliert 43 zuvor richtige Antworten und gewinnt drei. Von den 77 syntaktisch passenden Ausdrücken haben 33 den richtigen Namen, 50 die richtige Operation und 77 die richtige Zahl.

Die Präzisierung verändert gleichzeitig die Zahl der Reize und ihren Inhalt. Das Experiment allein trennt diese Wirkungen nicht. Die Aufgaben stammen aus einer engen Familie eingeübter deutscher Formulierungen. Eine Beurteilung allgemeiner Assistentenqualität benötigt [weitere Aufgabentypen](assistant-protocol.md).

## Ressourcen und Prüfung

Die Referenz nutzt die [lokale CPU-Konfiguration](assistant-reference.md) mit deaktiviertem Überlegungsmodus. Die GGUF-Datei umfasst 19.403.678.976 Byte. NERVA läuft auf der GPU, die eingefrorene Datei umfasst 3.092.503 Byte. Die unterschiedlichen Geräte, Tokenizer, Trainingsbudgets, Prozessstarts und Hintergrundlasten lassen keinen kontrollierten Effizienzvergleich zu.

| Messung | Fragen im Prozess | Laufzeit in s | CPU in s | Spitzen-RSS in KiB |
|---|---:|---:|---:|---:|
| NERVA, Gesamtfeld am Ende | 3.072 | 8,124 | 8,097 | 297.728 |
| NERVA, präzisiert | 96 | 1,932 | 1,919 | 296.888 |
| Qwen, ursprünglich | 96 | 475,756 | 4.440,853 | 29.633.660 |
| Qwen, präzisiert | 96 | 693,224 | 6.151,141 | 29.589.772 |

Für die ursprüngliche NERVA-Messung sind die 96 Antworten aus dem größeren Lauf extrahiert. Beim ersten Qwen-Versuch brach der Prozess nach zehn Fragen ab. Nach einem vollständigen Neustart umfassten die beiden ausgewerteten Referenzläufe 3.354 und 4.062 Eingabetokens sowie 662 und 660 Ausgabetokens. Der abgebrochene Versuch ist in der Tabelle ausgenommen. Die beiden Prüfer gleichen Modell- und Programmhashes, Einstellungen, Aufgabentexte und Reihenfolge mit der lokalen Referenz ab.

~~~sh
d=docs/benchmarks
q=$d/dialog-lexicon/words-qwen-16464.json.gz
m=$d/dialog-lexicon/compound-mix-16464.json.gz
python3 -B "$d/tools/dialog_identifier_compound_reference.py" "$q" --mix "$m"
python3 -B "$d/tools/dialog_identifier_compound_clarify.py" "$q" "$m" \
  "$d/dialog-lexicon/words-clarified-16464.json.gz"
~~~

[Ursprüngliche Referenz](dialog-lexicon/words-qwen-16464.json.gz) · [NERVA](dialog-lexicon/compound-mix-16464.json.gz) · [Beide mit Präzisierung](dialog-lexicon/words-clarified-16464.json.gz)
