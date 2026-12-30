# Reicht eine Pause zwischen Eingabereizen auch in neuen Netzen?

Im [ersten Versuch](dialog-words-serial-clock.md) gelangen mit einer
Pause nach den Eingaben in 57 von 60 neuen Dreiermengen alle sechs
Reihenfolgen. Mit einer Pause nach den Antworten waren es sogar 59,
doch dabei gelangen nur sechs von 36 geübten Einzelzeichen. Wir wählen
deshalb vorab die Eingabepause für eine unabhängige Prüfung über
mehrere Wortlängen.

## Versuchsaufbau

Zwanzig frische Starts 17041 bis 17060 erhalten jeweils denselben
gemischten [Lernplan](dialog-words-serial-protocol.md) in allen fünf
[Taktungen](dialog-words-serial-clock-protocol.md). Pro Start variieren
Graph, Reihenfolge und Aufteilung der Dreiermengen. Je 36.000 Aufgaben
in 1.500 Gruppen, keine geübten Wiederholungen und keine Viererfolgen.
Alle Ausgänge sind direkte neuronale Entscheidungen. Es gibt keinen
erneuten Zugriff auf früher eingegebene Zeichen. Wir verwenden die
ursprüngliche Übungsdauer und immer die letzte der vier Messungen.

## Vorab festgelegte Anforderungen

Die primäre Frage ist, ob `input` die Übertragung gegenüber `held`
verbessert und die kürzeren Wörter weiterhin sicher verarbeitet.
Die unabhängige Einheit ist ein Start. Wir zählen keine der sechs
Umstellungen als unabhängige Wiederholung.

- Mindestens 140 von 200 neuen Dreiermengen mit allen sechs Antworten
  einschließlich Punkt richtig. Bei mindestens 14 Starts müssen sieben
  oder mehr der zehn neuen Mengen gelingen.
- Mindestens 30 zusätzliche vollständige Mengen und bei mindestens
  14 Starts mehr als mit `held`.
- Mindestens 95 % der geübten Wörter **pro Länge**, also mindestens
  114/120, 570/600 und 1.140/1.200 Treffer.
- In höchstens 116 von 1.200 neuen Ausgaben darf an zweiter Stelle
  das letzte Zeichen anstelle der richtigen Mitte stehen.

`input` verändert sowohl die Dauer der Reize als auch ihre Abstände.
Den eigenständigen Beitrag der Pause beurteilen wir separat gegen
`fast` mit gleich langen Reizen, aber weniger Rechenschritten. Wir
verlangen dafür ebenfalls mindestens 30 zusätzliche vollständige
Mengen bei mindestens 14 siegreichen Starts. Wir geben die vier
Zeitpunkte und alle Pläne einschließlich `pulse` und `output` an.
Einzelergebnisse für gleichbleibende, unmittelbar wiederholte und
getrennt wiederholte Zeichen sowie längere Wörter zeigen die Grenzen.

~~~sh
python3 -B docs/benchmarks/tools/dialog_word_serial_confirm.py confirm.json.gz \
  --binary target/release/examples/neural_dialog --train confirm --jobs 2
~~~
