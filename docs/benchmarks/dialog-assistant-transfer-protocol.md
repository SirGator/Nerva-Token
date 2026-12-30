# Welche deutschen Aufträge kann ein einziger Graph ausführen?

Festgelegt vor den ersten Antworten. Bei [unbekannten Python-Namen](dialog-identifier-compound-transfer-language.md) gab es eine große Lücke zwischen bekannten und neuen deutschen Formulierungen. Wir prüfen jetzt, welche Fähigkeiten sich **gemeinsam** durch freies Erzeugen einer kurzen Antwort zeigen. Das ist ein Entwicklungsversuch mit klar begrenzten Aufgaben.

## Übungen

Die [synthetischen Fragen](tools/dialog_assistant_examples.py) bilden acht gleich große Bereiche mit je 1.536 Übungen. Die Reihenfolge zweier Wörter, zweier Namen oder zweier Zahlen wird umgekehrt. Bei der Auswertung bleiben für jedes Paar beide Richtungen außerhalb des Trainings. Für die Zuweisung einer Zahl an einen Namen sind stattdessen ganze Name-Zahl-Kombinationen zurückgelegt. Jedem Paar von Formulierungen entsprechen genau dieselben erwarteten Antworten.

| Gebiet | Aufgabe | Was innerhalb einer Gruppe wechselt |
| --- | --- | --- |
| Wort | Erstes oder zweites Wort nennen | Reihenfolge und verlangte Position |
| Änderung | Früheren oder jetzigen Namen angeben | Personen und Zeitpunkt |
| Beleg | Nummer nennen oder `unbekannt` | Genannte und erfragte Person |
| Vergleich | Zahlen vergleichen | Reihenfolge und Vergleichsrichtung |
| Python lesen | Ausgabe von `min` oder `max` | Zahlenreihenfolge und Funktion |
| JSON | Name und Nummer als Array oder Objekt | Person und Format |
| Ausdruck | Eine Operation in Python schreiben | Variable und Operation |
| Zusammengesetzter Name | Dieselbe Aufgabe mit zwei Namensteilen | Reihenfolge der Teile und Operation |

Dazu kommen 256 kurze echte Fragen mit einem Satz aus dem Trainingsanteil von [GermanQuAD](https://huggingface.co/datasets/deepset/germanquad/tree/16aa458eef26a021a3ad072f0acce63b129d355a), [Möller, Risch und Pietsch](https://arxiv.org/abs/2104.12741), CC BY 4.0. Die [Aufbereitung](tools/dialog_assistant_reading.py) entfernt Artikeltitel und Abschnittsüberschriften, begrenzt den Ausschnitt auf den ersten per Satzzeichen erkannten Satz und ergänzt eine Bitte um die genaue Textstelle. Wir verlangen, dass die erste annotierte Antwort vollständig im Ausschnitt liegt und im Fragetext fehlt. Der Ausschnitt kann trotz dieser Kontrolle mehrdeutig sein. Bei den 64 zurückgelegten Fragen sind Artikel, Sätze, Fragen und Zielantworten getrennt von den 256 Übungen. Die Auswahl erfolgt nach Prüfsumme der ID. Die reservierten Absätze und Fragen der [Jahresaufgabe](german-years.md) zur Entwicklung bleiben ausgenommen. Die Testdatei des Korpus wird nicht geöffnet. Das Programm rekonstruiert die Fragen lokal.

## 1.888 unabhängige Anfragen

* `pair` enthält 768 neue Kombinationen in geübten Satzmustern, je 24 Vierergruppen pro Gebiet.
* `phrase` formuliert genau diese 768 Fragen neu. In einer Achtergruppe müssen beide Fassungen aller vier Anfragen gelingen.
* `new` prüft dieselben Aufgaben wie bei Wort, Änderung und Beleg anstelle von bekannten Wörtern mit 16 neuen Kunstwörtern. Die 288 Fragen unterscheiden den Umgang mit unbekannten Zeichenfolgen von der Entscheidung, ob die verlangte Information gegeben ist.
* `read` umfasst die 64 zurückgelegten Textfragen. Die exakte Textstelle muss ohne Begründung erzeugt werden. Zusätzlich prüfen wir, wie oft überhaupt eine nichtleere zusammenhängende Textstelle aus dem Satz ausgegeben wird.

Jeder Versuch beginnt in Ruhe und erhält ausschließlich den Fragetext. Das Netz läuft bis zum eigenen Stopp oder bis zu 32 Ausgabetokens durch. Ausschließlich ein Stopp mit richtiger Antwort zählt. Ein Treffer verlangt nach Entfernen äußerer Leerzeichen im Regelfall die genaue Zeichenfolge. JSON vergleicht Schlüssel, Werte und Typen, lehnt doppelte Schlüssel ab und ignoriert die Reihenfolge der Felder. Für die beiden Schreibaufgaben erkennt der vorhandene [Ausdrucksprüfer](tools/dialog_programs.py) eine Variable, eine Operation und eine ganze Zahl. Er akzeptiert auch gleichwertige Vertauschungen bei Plus, Multiplikation und Vergleichen. Kein erzeugter Code wird ausgeführt. Es gibt keine nachträgliche Auswahl aus Kandidaten, Rechtschreibkorrektur oder Antwort eines zweiten Modells.

## Vorab festgelegte Auswertung

Primär berichten wir für jedes Netz die Anzahl vollständig gelöster Achtergruppen aus 192 sowie die Werte je Gebiet aus 24. Für einen ersten breiten Transfer verlangen wir mindestens **96 von 192**, mindestens **sechs von 24 in jedem Gebiet**, mindestens **24 von 72 vollständige Gruppen** mit neuen Kunstwörtern und **acht von 64** exakte Textstellen gemeinsam. Das sind selbst gesetzte Entwicklungsziele. Die Einzelergebnisse bleiben bei verfehltem Gesamtziel sichtbar. Die Endstände entscheiden. Zwischenstände sind Diagnosen.

Die [lokale Qwen-Referenz](assistant-reference.md) erhält alle 1.888 Fragen unverändert in ihrer Chatvorlage, ohne Werkzeuge, ohne Beispiele im Prompt und mit demselben Limit in den jeweils eigenen Tokens. Sie wird mit denselben Regeln ausgewertet. Für die vier Teilmengen wird der lokale Modellserver jeweils neu gestartet. Beide Systeme erhalten keine Ausgaben oder Parameter des jeweils anderen. Fragen, die NERVA strukturell aus den Übungen kennt, sind kein unabhängiger allgemeiner Modellvergleich. Auch ein gutes Ergebnis hier würde keine Gleichwertigkeit für allgemeine Assistenz belegen.

~~~sh
tools=docs/benchmarks/tools
python3 -B -m unittest discover -s "$tools" -p 'test_dialog_assistant*.py'
python3 -B "$tools/dialog_assistant_reading.py" "$GERMANQUAD"
python3 -B "$tools/dialog_assistant_transfer.py" work/reference \
    --reference "$LOCAL_REFERENCE" --data "$GERMANQUAD"
~~~

Der Aufruf benötigt für die lokalen Parquet-Daten `duckdb`. [Auswertung](tools/dialog_assistant_transfer.py) · [Datenprüfung](tools/test_dialog_assistant_examples.py) · [Textprüfung](tools/test_dialog_assistant_reading.py) · [Bewertungstests](tools/test_dialog_assistant_transfer.py)
