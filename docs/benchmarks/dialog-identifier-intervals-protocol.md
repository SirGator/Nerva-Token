# Übung bei wechselndem Abstand zum Antwortsignal

In der [eingefrorenen Kontrolle](dialog-identifier-pause.md) waren 154
von 256 neuen Variablenpaaren ohne Pause richtig, bei einem stillen Takt
15 und bei zwei Takten keines. Wir prüfen vor weiteren Änderungen an
der Zelldynamik, ob Übung mit wechselnden Abständen genügt.
Dies ist ein Entwicklungsversuch am bereits verwendeten Start 16464.

## Konstantes Modell und Zeitbudget

Alle sieben Varianten verwenden dieselben 8.064 Beispiele je Epoche,
514 direkte Ports je Seite, zwei Takte pro Token und das dreiphasige
Training mit Strukturentwicklung bei unveränderten Parametern des
[Satzpositionsversuchs](dialog-identifier-distance.md), Variante
`terminal`. 18 Epochen, 4.536 Updates zu 32 Fragen. Bei den Übungen
mit neuen Variablen endet die Eingabe direkt mit dem Variablennamen.
Jede zeitliche Änderung gilt auch für die übrigen Trainingsaufgaben.
Während der Pause laufen Netz und synaptische Spuren weiter.

| Kürzel | Zeitwahl | Dauer in Takten | Ort |
|---|---|---|---|
| plain | Ursprüngliche Kontrolle | 0 | – |
| one | Immer gleich | 1 | Unmittelbar vor Antwortsignal |
| outer | Innerhalb jedes Updates | 0, 2 | Vor Antwortsignal |
| near | Innerhalb jedes Updates | 0, 1, 2 | Vor Antwortsignal |
| batch | Einheitlich je Update | 0, 1, 2 | Vor Antwortsignal |
| early | Innerhalb jedes Updates | 0, 1, 2 | Ein Ereignis früher |
| late | Innerhalb jedes Updates ab Update 2.269 | 0, 2, 4 | Vor Antwortsignal |

Jeder Plan außer `plain` kostet genau 145.152 zusätzliche Netzwerktakte.
Die Verteilung hängt von der Initialisierung, dem Update und gegebenenfalls
vom Platz in einem Batch ab. Die Zielantwort bestimmt keine Pausen.

## Auswertung am festen Ende

Wir verwenden alle 512 bereits bekannten Prüfungsfragen mit 64 im
Training nicht enthaltenen Namen. Beide Richtungen eines Paars, etwa
`du` und `ud`, haben dieselbe Operation und Zahl. In allen drei
Bedingungen null, ein und zwei Takte vor dem Antwortsignal müssen beide
frei erzeugten Python-Ausdrücke korrekt sein. Maximal 256 Paare.
Das ist der primäre Messwert. Der Vergleich `near` mit `one` prüft bei
gleichem mittlerem Abstand die Variation. Mindestens 26 zusätzliche Paare
und höchstens 26 verlorene Paare ohne Pause gegenüber `plain` wären ein
Anlass zur unabhängigen Wiederholung. Andere Vergleiche sind explorativ.

Wir zählen zusätzlich Paare bis vier Takte, Zeiten nach dem Signal,
Satzzeichen, einzelne richtige Bestandteile, die 2.048 übrigen Aufgaben
sowie Laufzeit und Speicher. Keine angepasste Antwortauswahl und kein
Zwischenstand zur Auswahl des Endergebnisses.

[Versuch](tools/dialog_identifier_intervals.py) ·
[Tests](tools/test_dialog_identifier_intervals.py)
