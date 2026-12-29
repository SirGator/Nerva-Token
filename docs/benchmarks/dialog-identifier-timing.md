# Braucht ein unbekannter Variablenname mehr Zeit?

Ausgangspunkt sind die [vier Positionen im Auftrag](dialog-identifier-distance.md)
und [Pausen am eingefrorenen Graphen](dialog-identifier-pause.md).
Hier ändern wir die Zeitplanung bereits beim Lernen. Alle sieben
zusätzlichen Graphen starten mit Seed 16464. Die geteilten 514
Eingabe- und 514 Ausgabeports, die drei Entwicklungsphasen und der
Lernstoff bleiben wie im Positionsversuch. Jeder Graph erhält
18 × 8.064 Fragen, 4.536 Updates und 963.486 überwachte Übergänge.

**T** ist die normale Zahl der Netzwerktakte pro Token. **W** sind
zusätzliche leere Takte nach dem Antwortsignal vor der ersten
Entscheidung. Eine Verringerung von T verkürzt auch den Abstand
zwischen Operation, Zahl und Name. Die Leistung ist für die Form
gemessen, in der die jeweiligen Trainingsfragen gestellt wurden.

| Name im Auftrag | T + W | Geübte Ausdrücke / 2688 | Neue / 512 | Beide Richtungen / 256 | Alle 16 je Paar / 32 |
|---|---:|---:|---:|---:|---:|
| Anfang | 1 + 1 |294|35|0|0|
| Mitte | 1 + 1 |354|44|0|0|
| Ende mit Punkt | 1 + 1 |1183|155|21|0|
| Ende ohne Punkt | 1 + 1 |1765|259|81|4|
| Ende ohne Punkt | 1 + 2 |985|123|14|0|
| Ende ohne Punkt | 2 + 1 |1777|347|127|6|
| Ende ohne Punkt, andere Zellparameter | 2 + 0 |2077|292|74|3|
| Ende ohne Punkt, Referenz | 2 + 0 |1915|373|154|14|

Ein zusätzlicher freier Takt vor der Entscheidung senkt bei zwei
Takten je Token die Zahl korrekter Ausdrücke von 373 auf 347. Bei
einem Takt je Token sinkt sie mit einem zweiten freien Takt von 259
auf 123. Der alternative Start mit Gedächtnisfaktor 0,3 und
Aktualisierungskoeffizienten (−4, 8, −0,5) liefert mehr richtige
Übungsantworten und weniger richtige neue Ausdrücke als die Referenz.
Beim ursprünglichen längeren Auftrag lösen alle sieben neuen Graphen
0/512. Auch der Gewinn von 2 auf 35 einzelne Treffer bei frühem Namen
ergibt kein einziges korrektes Umkehrpaar.

Das Experiment trennt einen bekannten Operator von der Übernahme
eines neuen Arguments. Bei frühem Namen gelingen 507 Operationen und
507 Zahlen, aber nur 35 Namen. Es bleibt offen, ob eine breitere
Verteilung von Positionen und Übergängen bereits während des Lernens
diese Abhängigkeit reduzieren kann. Alle Vergleiche sind explorativ.

## Ressourcen und Wiederholung

Alle Graphen enden mit 1.220 Neuronen und 47.620 Synapsen. Mit
Schlusspunkt werden 6.133.446 Übergänge verarbeitet, ohne Punkt
6.085.062. Die Laufzeit hängt von gleichzeitig laufenden Messungen
ab. RSS bezieht sich auf den Trainingsprozess. Der GPU-Wert ist der
höchste gemessene Prozesswert im Abtastintervall.

| Messarchiv | Training in s | RSS in KiB | GPU in MiB |
|---|---:|---:|---:|
| [Anfang](dialog-lexicon/distance-early-16464-t1w1-base.json.gz) |218,88|351956|394|
| [Mitte](dialog-lexicon/distance-middle-16464-t1w1-base.json.gz) |211,30|351920|394|
| [Ende mit Punkt](dialog-lexicon/distance-late-16464-t1w1-base.json.gz) |213,32|351908|394|
| [Ende ohne Punkt, 1 + 1](dialog-lexicon/distance-terminal-16464-t1w1-base.json.gz) |213,20|350984|426|
| [Ende ohne Punkt, 1 + 2](dialog-lexicon/distance-terminal-16464-t1w2-base.json.gz) |216,77|354536|426|
| [Ende ohne Punkt, 2 + 1](dialog-lexicon/distance-terminal-16464-t2w1-base.json.gz) |374,32|375896|554|
| [Geänderter Zellstart](dialog-lexicon/distance-terminal-16464-t2w0-both.json.gz) |391,97|372196|522|

~~~sh
pruefer=docs/benchmarks/tools/dialog_identifier_distance.py
for datei in docs/benchmarks/dialog-lexicon/distance-*-16464-t*w*-*.json.gz
do
  python3 -B "$pruefer" "$datei" || exit 1
done
# Beispiel für eine Wiederholung nach CUDA-Build
ziel=$(mktemp -d)
python3 -B "$pruefer" "$ziel/anfang.json.gz" --train "$ziel/train" \
  --arm early --ticks 1 --response-wait 1
~~~

Die Endungen der Archivnamen bezeichnen Dauer, zusätzliche Pause
und Zellstart (`--ticks`, `--response-wait`, `--cells`). Der Prüfer
kontrolliert die Trainingsdatei, die Portzuordnung und das Zeitbudget.
Ausdrücke werden ausschließlich als Syntaxbaum bewertet.
