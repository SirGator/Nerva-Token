# Einzelaufträge und fortlaufende Dialoge abwechseln

Der vorab gewählte Plan `quarter` verfehlt das [Hauptziel](dialog-identifier-cycles-protocol.md). Bei einem Einzelauftrag pro vier Batches fehlen 14 Treffer an der ersten und 32 an der achten Position gegenüber dem Training mit Zweierfolgen. Gefordert waren mindestens 62 zusätzliche Treffer am Anfang und höchstens 31 verlorene am Ende. Die Schnittmenge steigt um 19.

Die explorative Variante `half` gewinnt am Anfang 68 und am Ende 12 Treffer. Sie löst 46 zusätzliche Aufgaben an jeder der acht Positionen. Trotzdem gelingt **kein einziges Gespräch mit acht durchgehend korrekten Ausdrücken** in diesem Lauf. Jede Anfrage enthält eine neue, vollständige Anweisung. Die Leistung ist damit von der [Anwendung einer früheren Anweisung](dialog-words-rule-trial-protocol.md) zu unterscheiden.

| Plan | Gruppengrößen je Update | Erste richtig | Achte richtig | Dieselbe Aufgabe in allen Positionen | Ganzes Gespräch richtig |
| --- | --- | ---: | ---: | ---: | ---: |
| pairs | 2 | 1.087 | 1.085 | 698 | 1 |
| quarter | 1, 2, 2, 2 | 1.073 | 1.053 | 717 | 1 |
| half | 1, 2 | 1.155 | 1.097 | 744 | 0 |
| four | 1, 4, 4 | 862 | 727 | 300 | 0 |

Jede Ergebnisspalte hat 3.072 Fälle. Die gleiche Zahl verbundener Übergänge in `pairs` und `four` geht mit sehr verschiedenen Ergebnissen einher. Über alle Positionen gelingen bei `half` 164 neue Kombinationen statt 114 bei `pairs`, aber nur 132 Fälle mit dem Namen ganz am Ende statt 162. Alle vier Pläne bleiben bei null durchgehend gelösten Aufgaben für die 256 ungeübten Variablennamen und die 512 Buchstabenpaare in ihrer ursprünglichen Form. Im [neuen Namenstest](dialog-identifier-compound-protocol.md) bleiben alle Bestandteile einzeln vertraut.

## Aufwand und Reproduktion

Ein Entwicklungsstart 16464, dieselben 145.152 Aufträge, 4.536 Aktualisierungen und 963.486 Antwortziele je Plan. Alle Netze enden mit 1.220 Neuronen und 47.620 Synapsen. Der Kontrolllauf `pairs` wiederholt den [früheren Zweierlauf](dialog-identifier-conversations.md) mit identischer Modellprüfsumme und identischen Antworten einschließlich der Zwischenmessungen. Die Zeiten hängen von der übrigen Last auf dem Rechner ab.

| Plan | Übergänge | Letzter Trainingsverlust | Training s | CPU s | Spitze KiB | GPU-Stichprobe MiB | Prüfungen s / CPU s / KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pairs | 6.181.830 | 0,191 | 559,3 | 554,8 | 386.376 | 298 | 76,0 / 75,6 / 300.628 |
| quarter | 6.163.686 | 0,184 | 492,2 | 490,4 | 389.208 | 362 | 76,3 / 76,1 / 300.828 |
| half | 6.145.542 | 0,193 | 452,2 | 444,2 | 388.232 | 330 | 85,4 / 72,4 / 299.848 |
| four | 6.181.830 | 0,357 | 511,5 | 497,2 | 385.428 | 330 | 76,5 / 76,2 / 299.740 |

Die [gespeicherten Messungen](dialog-lexicon/) sind mit Python ohne GPU nachprüfbar.

~~~sh
python3 -B docs/benchmarks/tools/dialog_identifier_cycles.py \
  docs/benchmarks/dialog-lexicon/cycles-*-16464.json.gz \
  --prior docs/benchmarks/dialog-lexicon/conversations-2-16464.json.gz
~~~
