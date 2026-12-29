# Die Fähigkeit, einen Namen zu schreiben, und ihre Nutzung im Python-Auftrag

Der direkte Sprachgraph schreibt nach reiner Übung 544/544
geübte und **58/64 neue** Namen korrekt. Bei ausschließlichem
Wechsel zu kurzen deutschen Befehlen fällt die frühere Aufgabe auf
0/64. Durchgehend gemischte Aufgaben bewahren am Ende 51/64
Schreibweisen. Dennoch werden auch dann bei keiner der 256
Aufgaben beide umgekehrten Variablennamen richtig im vollständigen
Ausdruck verwendet.

## Drei Aufgaben bei gleicher Gesamtmenge

* **Schreiben** verlangt beispielsweise auf `ud` die Fortsetzung
  `ud` mit regulärem Ende. Die Kopie liefert das Netz selbst.
* **Kurzbefehl** verlangt zu „Addiere 1 zu ud.“ den Ausdruck
  `ud + 1`. Die Prüfung umfasst 64 neue Namen und acht Operationen.
* **Auftrag** verwendet dieselben Namen und Operationen in der
  vollständig formulierten deutschen Frage mit Python-Anweisung
  und gewünschtem Format aus der [bisherigen Prüfung](dialog-lexicon-speed.md).

Alle Graphen erhalten dieselben 145.152 Beispiele, 3.256.002 Übergänge
und 813.408 Zielentscheidungen in 4.536 Updates. Jede der 8.064
Auftragszeilen wird sechsmal verwendet, jede der 2.688 Schreib-
und 2.688 Kurzbefehlszeilen jeweils 18-mal. Die direkten Ports
stammen unverändert aus denselben 5.376 gemeinsamen Zeilen.
Bei vier neuen Namen bildet die Kodierung einen zusammengeführten
Port, bei den übrigen 60 werden zwei einzelne Zeichen verwendet.
Ein gezieltes Einfügen einer Variablen in die Antwort findet nicht statt.

Bei der Blockübung folgen jeweils sechs Epochen Schreiben, Kurzbefehl
und Auftrag aufeinander. Die umgekehrte Reihenfolge vertauscht nur
den ersten und letzten Block. Bei der Mischung enthält jede Epoche
gleich viele Beispiele der drei Aufgaben. Bei der Wiederaufnahme
folgen auf je drei Epochen Schreiben und Kurzbefehl sechs gemeinsame
Epochen beider Aufgaben. In den letzten sechs wechseln reine
Auftragsepochen mit Durchgängen durch alle Zeilen.
Die drei Phasen verwenden dieselben Updategrenzen, wobei sich die
Zuordnung zu den einzelnen Aufgaben ändert.

## Entwicklung der Antworten

Zwei Takte je Token. Bei den Befehlen zählt nur ein korrekter
Python-Ausdruck mit richtigem Namen, richtiger Operation, richtiger
Zahl und regulärem Ende. Die Spalte Anfang prüft bei der isolierten
Schreibaufgabe die richtigen ersten Zeichen auch bei nachfolgendem
Zusatztext. Der Graph generiert ohne erzwungenen Präfix.

| Übung | Epoche | Schreiben geübt / 544 | Anfang neu / 64 | Schreiben neu / 64 | Kurzbefehl / 512 | Auftrag / 512 |
|---|---:|---:|---:|---:|---:|---:|
| [Blöcke](dialog-lexicon/spelling-first-2-0-16464.json.gz) |6|544|58|58|0|0|
| |12|0|5|0|15|0|
| |18|0|4|0|1|0|
| [Gemischt](dialog-lexicon/spelling-mixed-2-0-16464.json.gz) |6|505|51|51|27|1|
| |12|541|50|50|57|13|
| |18|543|51|51|55|25|
| [Umgekehrt](dialog-lexicon/spelling-last-2-0-16464.json.gz) |6|0|4|0|11|19|
| |12|0|7|0|61|14|
| |18|544|51|51|0|0|
| [Wiederaufnahme](dialog-lexicon/spelling-review-2-0-16464.json.gz) |6|0|0|0|0|0|
| |12|0|0|0|0|0|
| |18|0|0|0|0|0|

Die reine Vorübung löst 26/32 Umkehrpaare beim Schreiben nach
sechs Epochen. Die Mischung erreicht 20/32 am Ende. Beim Kurzbefehl
gelingen in der Mischung nach zwölf Epochen 3/256 Paare, am Ende
keines. Bei der Wiederaufnahme laufen zuletzt sämtliche 512
vollständigen Aufträge in die Ausgabelängengrenze. Das Ende der
Blockübung belegt deutliche Interferenz zwischen Aufgaben. Ob der
Graph dabei eine interne Repräsentation verliert oder eine andere
Antwortfunktion wählt, folgt daraus nicht.

## Taktung und Kosten

Ein weiterer Vergleich verwendet einen Takt je Token plus zwei
Takte vor Beginn der Antwort. Bei [Blockübung](dialog-lexicon/spelling-first-1-2-16464.json.gz)
schreibt er bei Epoche sechs 48 neue Namen, am Ende keinen. Bei
[Mischung](dialog-lexicon/spelling-mixed-1-2-16464.json.gz) schreibt
er am Ende 30 und löst 28 Kurzbefehle und 13 vollständige Aufträge.
Bei beiden fehlen wiederum vollständige Auftragspaare.

| Übung | Takte + Pause | Training s | Max. RSS KiB | GPU-Stichprobe MiB | Letzte Trainings-NLL |
|---|---|---:|---:|---:|---:|
| Blöcke |2+0|196,07|359672|522|0,9774|
| Gemischt |2+0|211,61|370312|490|0,2611|
| Umgekehrt |2+0|225,21|359668|458|0,0328|
| Wiederaufnahme |2+0|196,65|353980|458|4,1559|
| Blöcke |1+2|120,36|356420|362|2,1295|
| Gemischt |1+2|132,93|354356|362|0,3067|

Die letzte NLL bezieht sich auf den jeweiligen Trainingsabschnitt.
Bei umgekehrter Übung enthält dieser nur Schreibaufgaben. Alle
Läufe verwenden den Start 16464, die RTX 3060 und enden bei 1.220
Zellen und 47.620 Synapsen. Die GPU-Angabe ist die höchste
Prozessstichprobe im Abstand von 500 ms. Prüfsummen, Lernverläufe,
vollständige Antworten sowie die getrennten Kosten jeder Prüfung
sind in den Archiven enthalten. Die Ergebnisse dienen der
Ursachensuche an einem Start.

~~~sh
tools=docs/benchmarks/tools
for a in docs/benchmarks/dialog-lexicon/spelling-*.json.gz
do
  python3 -B "$tools/dialog_spelling.py" "$a"
done
python3 -B -m unittest discover -s "$tools" -p test_dialog_spelling.py
cargo build --release --locked --example neural_dialog --features checkpoint,cuda
root=$(mktemp -d)
for a in first mixed last review
do
  python3 -B "$tools/dialog_spelling.py" "$root/$a.gz" --arm "$a" --train "$root/$a"
done
for a in first mixed
do
  python3 -B "$tools/dialog_spelling.py" "$root/$a-1.gz" --arm "$a" \
    --ticks 1 --wait 2 --train "$root/$a-1"
done
~~~

Die [Positionsprüfung](dialog-identifier-distance.md) verschiebt den
Namen innerhalb desselben Auftrags und prüft nach dem Training alle
Positionen einschließlich der ursprünglichen Form.
