# Verändert die Temperatur beim Lernen die Wiedergabe von ABA?

Die [Wiederholungsversuche](dialog-words-serial-neighbors.md) liefern
mit Pause bei ABA null Treffer, ohne Pause brechen die kürzeren Wörter
ein. Wir prüfen die vorhandene gemeinsame Ausgabetemperatur T des
direkten Graphen während des gesamten Trainings.

Bei Aktivität aᵢ des Ausgabeneurons i ergibt sich die Wahrscheinlichkeit
pᵢ durch Softmax über aᵢ/T. Für Ziel j beträgt der direkte Beitrag der
negativen Log-Wahrscheinlichkeit zum Gradienten nach aᵢ

~~~text
(pᵢ − 1[i = j]) / T .
~~~

Der Fehler wirkt über die rekurrenten Zustände auch auf frühere Takte.
Ein kleineres T kann die Korrektur an engen Entscheidungen verstärken,
zugleich können zu sichere Vorhersagen fast nichts mehr beitragen.
Für fest vorgegebene Aktivitäten ändert T die
[mathematische Rangfolge](https://github.com/SirGator/NERVA_Math/blob/main/Token/Memory/DirectPorts.lean)
nicht. Das ist eine Veränderung der Ausbildung. Für die spätere Auswahl
der Antworten werden alle Ausgänge mit derselben Regel beobachtet.

## Vorab festgelegter Pilot

Sechs bekannte Starts 17035 bis 17040, je zwei [Zeitpläne](dialog-words-serial-clock-protocol.md)
`input` und `fast` des ursprünglichen Programms `balanced` einschließlich
aller drei Arten geübter Wiederholung. T beträgt jeweils 0,005, 0,01,
0,02, 0,04 oder 0,08. Je 1.500 Updates, 36.000 Übungsfragen und exakt
gleiche Reihenfolge. Die Referenz 0,02 muss die vier früheren
Gewichtsstände je Start und Zeitplan reproduzieren. Die Anzeige des
Auswahlprogramms ist auf fünf freie Zeichen begrenzt. Es erfolgt kein
nachträgliches Anpassen von T.

Primär prüfen wir vor dem Lauf, ob das Verdoppeln von 0,02 auf 0,04
bei `input` die getrennte Wiederholung ABA wieder erreichbar macht.
Mindestens 54 zusätzliche Treffer von 180, mindestens vier der sechs
Starts mit Gewinn und höchstens drei vollständige neue Dreiermengen
sowie höchstens zehn kürzere Wörter Verlust sind erforderlich.

Als allgemeiner Kandidat für eine Wiederholung gilt ein Netzplan erst
ab 42 von 60 vollständigen neuen Dreiermengen, mindestens 342 von
360 geübten Dreiern mit drei verschiedenen Zeichen, mindestens
206 von 216 kürzeren Wörtern und mindestens 144 von 180 für **jede**
Wiederholungsart. Die Suche über zehn Varianten ist explorativ.

~~~sh
python3 -B docs/benchmarks/tools/dialog_word_serial_temperature.py temperature.json.gz \
  --binary target/release/examples/neural_dialog --train temperature --jobs 2
~~~
