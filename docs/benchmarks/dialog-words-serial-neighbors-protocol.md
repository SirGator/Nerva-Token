# Wörter mit zwei gleichen Buchstaben gemeinsam mit ihren Nachbarn lernen

Im [Taktversuch](dialog-words-serial-clock.md) behinderten einfache
Wiederholungen die Übertragung auf drei verschiedene Zeichen. Als
Anregung dient die [Forschung zum Lernen durch Vergleich](https://pubmed.ncbi.nlm.nih.gov/23138567/).
Dort geht es um menschliches Kategorienlernen. Wir prüfen, wie sich die
Zusammensetzung eines gemeinsamen Gewichtsupdates in NERVA auswirkt.

## Vor dem Training

Bei dem [bisherigen Lernplan](dialog-words-serial-repeats-protocol.md)
gibt es unter den 900 Updates mit drei Buchstaben 300 ausschließlich
mit Wiederholungen und 600 ausschließlich ohne. Wir lassen alle
36.000 Übungsfragen, ihre Häufigkeiten, die 600 anderen Updates sowie
die Position jedes Updates im Zeitplan der Wortlängen unverändert.
Je Netz die gleichen 1.500 Schritte mit je 24 Aufgaben, davon
7.200 Aufgaben mit Wiederholung. Die 60 unbekannten Dreier und alle
ihre Umstellungen bleiben wie zuvor zurückgehalten.

Für jede Folge vom Typ AAB, ABA oder ABB wählen wir eine der beiden
gleichen Stellen. In den geübten Dreiern mit drei verschiedenen Zeichen
gibt es genau zwei Folgen, die sich nur an dieser Stelle unterscheiden.
Zum Beispiel hat AAB bei gegebener erster und letzter Stelle zwei
solche Alternativen. Alle drei Aufgaben erhalten ihr eigenes normales
Vorhersageziel. Das Netz erfährt weder die Zuordnung noch die veränderte
Stelle. In jedem zweiten Durchgang wechselt die Wahl vom früheren zum
späteren Vorkommen. Insgesamt 80 Durchgänge über je 90 Wiederholungen.
Jeder geübte Dreier mit drei verschiedenen Zeichen erscheint pro Durchgang
genau dreimal, einmal je Form der Wiederholung.

- `near` legt je acht der Dreiergruppen in dasselbe Update.
- `shift` belässt jede Wiederholungsaufgabe im gleichen Update. In
  Fenstern von je fünf Dreierupdates rücken die 16 Begleitaufgaben gemeinsam
  zyklisch ein Update weiter. Zufällige Alternativen innerhalb derselben
  Gruppe bleiben möglich. Wir zählen ihre Häufigkeit.
- `loose` mischt die 120 Beispiele jedes solchen Fensters einzeln.
  Damit wird auch das Verhältnis innerhalb eines Updates variabel.

Die gleichen sechs Pilotstarts 17035 bis 17040 erhalten jeden Plan bei
`input` und `fast`. Die bereits trainierten Netze mit den getrennten
Updates dienen nur der Einordnung. Die Programme vergleichen die
Übungsmengen exakt. Die Auswertung arbeitet mit allen 612 frei
erzeugten Antworten je Messzeitpunkt.

## Entscheidung

Primär gilt `near` gegen `shift` bei `input` nach 1.500 Updates.
Wir verlangen mindestens **54 zusätzliche Treffer** unter den 540
geübten Wiederholungen bei mindestens vier der sechs Starts mit
strengem Gewinn. Dabei dürfen gegenüber `shift` höchstens drei der
60 vollständig richtigen neuen Dreiermengen und höchstens zehn der
216 kürzeren Wörter verloren gehen. Die beiden anderen Vergleiche
und die Aufteilung nach Wiederholungsposition dienen der Diagnose.
Ergebnisse auf den bekannten Starts sind Hinweise für eine neue
unabhängige Prüfung.

~~~sh
python3 -B docs/benchmarks/tools/dialog_word_serial_neighbors.py neighbors.json.gz \
  --binary target/release/examples/neural_dialog --train neighbors --jobs 2
~~~
