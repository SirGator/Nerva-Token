# Hilft ein gemeinsamer Zeitabstand für Eingabe und Ausgabe?

Die ersten beiden fertigen `spaced`-Graphen des
[Abstandsvergleichs](dialog-words-serial-digit-clock-protocol.md)
steigen von 352 auf 1.274 und von 502 auf 1.016 richtige neue
Folgen. Noch während dieser Vergleich läuft, legen wir eine
Anschlussfrage fest. Hilft ein weiterer Takt zwischen den Ziffern?
Und verringert oder vergrößert ein breiterer Kern den Effekt?

## Gekreuzter Versuch

Die vier bekannten Starts 17111 bis 17114 erhalten die
[gleichen Übungspakete](dialog-words-serial-digits-protocol.md)
mit den gleichen Tauschvergleichen. Alle Reize dauern einen Takt.
Wir testen jeden Plan mit 32 und 64 Kernzellen. Die zwölf
Eingangsneuronen behalten je 24 Verbindungen zum Kern. Die zwölf
Ausgabeneuronen bekommen je 24 Zuflüsse und drei Rückverbindungen.
Im Kern bleibt die Zahl rekurrenter Kontakte je Zelle bei zwölf.
Die Graphen starten mit 56 oder 88 Zellen und 996 oder 1.380 Synapsen.
Abgesehen von den notwendigen Unterschieden in der Anfangsverschaltung
bleibt das Trainingsverfahren gleich. Die Struktur bleibt fixiert.

| Zeitplan | Pause je Eingabelücke | Pause nach Fragezeichen | Pause je Antwortziffer | Erster Entscheid | Letzter Entscheid |
|---|---:|---:|---:|---:|---:|
| `spaced` | 1 | 4 | 2 | 13 | 25 |
| `spread` | 2 | 0 | 2 | 13 | 25 |
| `regular` | 2 | 2 | 2 | 15 | 27 |

Die erste und die zweite Zeile haben dieselben fünf Entscheidungszeitpunkte.
Im zweiten Fall fällt die erste Entscheidung schon beim Fragezeichen.
Die letzte relevante Ziffer liegt dann vier Takte zurück, das Fragezeichen
ist in jeder Frage gleich. Die dritte Zeile trennt alle Reizanfänge und
die erzeugten Zeichen um jeweils drei Takte. Sie benötigt acht Prozent
mehr Rechenschritte. Die Durchgänge mit 32 Kernzellen und `spaced`
müssen die freien Ausgaben und die Gewichte aller vier früheren
Zwischenstände trotz der neuen Zeitoption identisch reproduzieren.

## Entscheidung vor dem Training

Primär vergleichen wir `spread` mit `spaced` bei 32 Kernzellen. Für
einen Vorteil bei gleich viel Rechenzeit verlangen wir 800 zusätzliche
richtige neue Folgen unter 8.000, Gewinne bei drei Starts und höchstens
400 verlorene geübte Folgen. Gleich viel Rechenzeit bezeichnet hier
die Zahl der neuronalen Takte bei identischem Graphen. Gemessene
CPU-Zeiten berichten wir getrennt. Dieselben Grenzen verwenden wir
beschreibend bei 64 Zellen und für `regular` gegenüber `spread`.

Für alle sechs Bedingungen gilt erneut das absolute Ziel von 7.200
neuen und 30.400 geübten Folgen sowie mindestens 1.600 neuen bei
drei Starts. Wir vergleichen die Breite innerhalb jedes Plans und
zeigen die Änderung des Abstandseffekts bei doppelter Breite.
Es handelt sich um eine weitere Untersuchung der vier Pilotstarts.
