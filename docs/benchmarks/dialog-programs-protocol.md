# Verbessert eine wechselnde Satzfolge das Erzeugen von Python-Ausdrücken?

[Vorherige Dialogversuche](dialog-gate.md) ergaben nach sechs
unabhängigen Initialisierungen viele richtige einfache Ausdrücke für
bekannte Formulierungen und keinen einzigen bei neuem Wortlaut.
Der folgende Entwicklungsversuch trennt Satzstellung, Wortwahl,
Namen und Zahlendarstellung. Er ist eine eng begrenzte Teilaufgabe
der Programmierassistenz.

## Kontrolle der Trainingsdaten

Die [neuen Beispiele](tools/dialog_programs.py) enthalten jeweils drei
deutsche Sätze. Sie legen die Programmiersprache fest, beschreiben die
Operation und fordern eine knappe Antwort. In `fixed` wird jedes
Beispiel dreimal gleich präsentiert. In `varied` stehen die drei
Sätze je einmal in der ursprünglichen Reihenfolge und den beiden
zyklischen Vertauschungen. Die Antwort bleibt gleich. Keine Verwendung
der Assistentenprüffragen, älterer Graphen oder Referenzantworten.

16 Variablennamen, je sieben unterschiedliche Ziffern, acht Operationen,
drei Formulierungen und drei Präsentationen ergeben 8.064 Beispiele.
Die acht Aufgaben sind Addition, Subtraktion, Multiplikation,
Ganzzahldivision, Modulo, größer, kleiner und ein Indexzugriff.
Die Wortzählungen sind paarweise identisch. Bei getrennten Leerzeichen
bleiben die kodierten Längen bei einer Vertauschung dieser vollständigen
Sätze gleich. Wir prüfen die Gesamtzahl der Schritte und Lernziele.

Jeweils neu initialisiertes direktes Netz mit Seed 16459, zwölf
Epochen, Batchgröße 32, bis zu 256 Wortteilverschmelzungen, getrennte
Leerzeichen, 160 Kernzellen, Grad 40, drei Takte pro Token und Lernrate
0,008. Drei Phasen mit Strukturentwicklung, Zellgedächtnis 0,65,
Zellregel (−1, 4, −0,5) und [lokaler Schreibhemmung](dialog-writes.md).
Es zählt der letzte exportierte Graph.

## Tests und Entscheidung

Je 256 Fälle, gierige Fortsetzung mit maximal 32 Ausgabetokens.
Kein zusätzlicher Hinweis, kein nachträgliches Korrigieren. Die
Testausdrücke kommen als Zielzeichenfolge im Training nicht vor.

| Gruppe | Veränderung |
|---|---|
| combination | Bekannte Satzfolge, zwei ausgelassene Ziffern je Variable |
| permutation | Eine von drei in beiden Trainingsplänen fehlenden Satzfolgen, gleiche Ziele wie bei combination |
| paraphrase | Andere Formulierung, darunter Frageform und andere Formatbitte |
| identifier | Acht neue Variablennamen, bekannte Grundform |
| digits | Zwei Ziffern für einen Operanden, bekannte Grundform |

Das primäre Entwicklungsziel sind **mindestens 128 strukturell
richtige Ausdrücke von 256 bei permutation** und ein Gewinn von
mindestens 32 gegenüber `fixed`. Für die engere Frage nach Übertragung
auf andere Formulierungen verlangen wir unabhängig davon mindestens
128 von 256 bei `paraphrase`. Alle Gruppen sowie Namen, Operatoren,
Operanden, wortgenaue Treffer, Abbrüche und Ressourcen werden getrennt
berichtet. Die Testgruppen benutzen verwandte Aufgaben und teils
dieselben Antwortziele. Ein einzelner Seed zeigt keine Streuung.

Die Prüfung liest nur einen begrenzten Python-Syntaxbaum. Sie
vergleicht Variable, Operation und ganzzahligen Operanden, erlaubt
Klammern, Leerraum und vertauschte Argumente bei Addition und
Multiplikation sowie umgedrehte äquivalente Vergleiche. Kommentare,
Zuweisungen, Aufrufe, zusätzliche Ausdrücke und unvollständige Ausgaben
zählen als Fehler. Der Auswertungscode führt generierte Programme nie
aus. Die Regeln decken nur diesen eingeschränkten Ausdrucksraum ab.

## Vergleich und Reproduktion

Die [lokale Qwen-Referenz](assistant-reference.md) läuft auf
160 vorab festgelegten Fragen, vier pro Gruppe und Operation,
bestimmt durch den Hash der Kennung. Vergleichbar sind nur die
genau gleichen 160 Fragen aus den NERVA-Läufen. Die Prüfsummen
für die vollständige und die kleinere Folge werden im
[Versuchsprogramm](tools/dialog_program_runs.py) vor der Ausführung
kontrolliert. Der kleine Vergleich definiert keinen Ersatz für
Entwicklungswerkzeuge oder eine allgemeine Qualitätsgrenze.

~~~sh
cargo build --release --locked --features cuda,checkpoint --example neural_dialog
run=docs/benchmarks/tools/dialog_program_runs.py
python3 -B "$run" /tmp/fixed.json.gz train /tmp/fixed fixed
python3 -B "$run" /tmp/varied.json.gz train /tmp/varied varied
python3 -B "$run" /tmp/ref.json.gz reference "$REFERENCE"
python3 -B "$run" /tmp/varied.json.gz
~~~
