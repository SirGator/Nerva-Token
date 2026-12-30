# Wann hilft die gemeinsame Bewertung zweier Antworten?

**Das reine Vertauschen der Endsilben wird in einem Versuch häufiger
erkannt. Gleichzeitig gehen andere Unterscheidungen verloren.** Bei
starkem Zusatzgewicht und Paarung nach Frage sind 210 von 288
Vertauschungspaaren richtig, aber nur ein ganzer Name von 144.
Die Kontrollpaarung mit verschobenen Beispielen erreicht bei kleiner
Gewichtung 16 ganze Namen. Das spricht gegen die Annahme, dass die
gezielte Paarung allein den Fortschritt erklärt.

## Was wird verglichen?

Die 39 Graphen beginnen mit den drei Startwerten 16530–16532.
Sie erhalten genau die [späte Übung mit vertauschten Endsilben](dialog-words-suffix.md)
aus `finish`. Die 24 Aufgaben jedes Updates bleiben erhalten.
Der Vergleich von je zwei Antworten fügt während des Trainings
eine [Zusatzaufgabe für die erste vorherzusagende Token-ID](../neural-dialog.md)
hinzu. Das Netz muss die richtigen Anfangszeichen `4`, `2` oder `?`
in der richtigen Zuordnung bevorzugen. Der Punkt bleibt ein
gewöhnliches Lernziel. Beim Test sieht das Netz jede Frage einzeln.

* `question` paart für beide Tiere eine passende Antwort mit
  einer fehlenden bei gleicher Frage. Das dritte Paar ändert die
  Tierart bei passender Definition.
* `definition` hält bei den ersten beiden Paaren die Definition
  fest und ändert den erfragten Namen. Ist in der ursprünglichen
  Negativaufgabe keine Definition gegeben, bleibt sie dort auch
  jetzt aus. Das dritte Paar vergleicht wieder die Tierarten.
* `shift` nimmt die Reihenfolge aus `question` und rotiert pro
  Tier die Negativzeilen über die vier Gruppen im
  Batch. Damit entfällt die gezielte Paarung.
* `plain` benutzt die Reihenfolge von `question` ohne Zusatzverlust.
  Bei unveränderten Batches ändert schon diese Umordnung die Zahl
  gelöster Tauschpaare von 145 auf 98. Die Reihenfolge bei der
  Gradientenaddition kann daher eine Rolle spielen.

Pro Update sind es 48 gewöhnliche Ziele sowie zwölf ungleiche
Zuordnungen mit Gewicht 1, 4 oder 32 und Temperatur 1.
`sharp` verwendet Gewicht 4 und Temperatur 0,25. Die Prüfung
rekonstruiert die Reihenfolge und die gesamte Trainingsmasse.

## Freie Antworten nach vier Epochen

„Tausch“ verlangt für dieselbe Frage zwei richtige Antworten auf
passende und vertauschte Definitionen. „Alle fünf“ verlangt
zusätzlich die drei Einzeländerungen. Je 288 Gruppen.
Für einen ganzen Namen müssen zu beiden Tierarten alle 48 Fragen
einschließlich der 47 anderen Namen stimmen, dazu die Frage ohne
Definition. Das sind 97 Antworten pro Name, jeweils mit Punkt.

| Paarung | Gewicht | Passend | Tausch | Alle fünf | Ganze Namen /144 |
|---|---|---:|---:|---:|---:|
| plain | 0 | 288 | 98 | 18 | 0 |
| question | 1 | 284 | 147 | 33 | 9 |
| definition | 1 | 286 | 194 | 14 | 0 |
| shift | 1 | 280 | 159 | 40 | 16 |
| question | 4 | 252 | 11 | 5 | 0 |
| definition | 4 | 280 | 0 | 0 | 0 |
| shift | 4 | 272 | 117 | 36 | 1 |
| question | 32 | 227 | 210 | 9 | 1 |
| definition | 32 | 279 | 39 | 6 | 0 |
| shift | 32 | 288 | 96 | 0 | 0 |
| question | sharp | 245 | 188 | 0 | 0 |
| definition | sharp | 288 | 0 | 0 | 0 |
| shift | sharp | 288 | 0 | 0 | 0 |

## Messaufwand

166 Neuronen, 3.801 Synapsen, je 3.816 Updates, 91.584 Aufgaben,
2.514.744 Übergänge und 183.168 Zielzeichen. Training 10.588,39 CPU-s,
freie Antworten 727,08 CPU-s, Einfrieren 1,02 CPU-s. Höchster RSS
eines Prozesses 228.628 KiB. Entwicklungsdaten mit drei Starts.

~~~sh
cd docs/benchmarks
python3 -B tools/dialog_word_assignments.py dialog-words/assignments.json.gz
python3 -B tools/dialog_word_acquisition.py dialog-words/assignments.json.gz
~~~

[Programm](tools/dialog_word_assignments.py) · [Daten](dialog-words/assignments.json.gz) · [Vier Kombinationen](dialog-words-squares.md)
