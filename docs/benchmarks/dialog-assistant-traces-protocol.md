# Wann wirkt die kurzzeitige synaptische Spur beim gemeinsamen Dialogtraining?

Beim [ersten Graphen](dialog-assistant-choice.md) kostet das Löschen
der Spuren unmittelbar nach der Frage nur drei bisher erfolgreiche
Entscheidungspaare, eines kommt hinzu. Das betraf 384 Paare, jeweils
nur die erste Stelle, an der sich die beiden richtigen Antworten
unterscheiden. Bis zum Eingriff können die Spuren bereits
Zellaktivitäten verändert haben. Wir prüfen deshalb zusätzlich die
**gesamte freie Antwort** bei veränderter Schreibstärke ab dem ersten
Eingabereiz.

## Vor dem ersten Eingriff während der ganzen Folge

Die vier eingefrorenen Netze am Ende des [gemeinsamen Trainings](dialog-assistant-practice-protocol.md)
geben alle 2.720 Antworten aus der Übungsstichprobe und den
Entwicklungsfragen erneut aus. Jede Frage beginnt in Ruhe. `0.65`
muss als expliziter Kontrollwert alle bisherigen Tokenfolgen bis zum
Stopp bzw. Längenlimit reproduzieren. `0.325` halbiert den Beitrag
neuer Schreibvorgänge, `0` schaltet sie vollständig aus. Die neuronale
Dynamik, der Ausgabezeitpunkt, alle Langzeitparameter und die
Reihenfolge bleiben gleich. Alle Eingriffe verwenden dieselbe
ausführbare Datei wie das Training.

Wir messen pro Teilmenge die Zahl veränderter Tokenfolgen, verlorene
und neue Treffer sowie die Änderung vollständig gelöster Achtergruppen.
Für `all` gilt als erster Hinweis auf einen nützlichen Beitrag, wenn
der vollständige Wegfall bei den **1.536 Fragen der beiden Fassungen**
mindestens 32 richtige Antworten netto kostet, die Halbierung
dazwischen liegt und mindestens zwei der drei weiteren Netze ebenfalls
an Treffern verlieren. Gegenläufige Änderungen werden getrennt
berichtet. Bei nur einem Startwert ist auch ein solcher Unterschied
eine Beobachtung an diesen Netzen. Es ist kein allgemeiner Beleg für
oder gegen synaptischen Speicher.

~~~sh
d=docs/benchmarks
python3 -B "$d/tools/dialog_assistant_traces.py" work/traces-all.json.gz \
  "$d/dialog-assistant/all-17034.json.gz" --data "$GERMANQUAD" \
  --binary target/release/examples/neural_dialog --graphs work/all-17034
~~~
