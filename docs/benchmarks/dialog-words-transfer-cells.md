# Die Wirkung der Wortreihenfolge im Verlauf einer Frage

Im [Versuch mit später Übung](dialog-words-suffix.md) gelingt dem Netz mit Start
16531 die Unterscheidung von `Zaluko` und `Zakolu` bei identischer
Frage über alle 96 Vergleiche. Direkt nach dem Wort bestimmt die
Herkunft der Eingabezellen in **96/96** dieser Vergleiche die erste
Antwort in sämtlichen Zustandskombinationen. Unmittelbar vor dem
Fragezeichen ist das bei **0/96** der Fall. Zu diesem Zeitpunkt legt in
64 Fällen die Herkunft der inneren Zellen alle Antworten fest.

## Welche Änderung hat welche Wirkung?

Die Untersuchung von [Reiz und Position bei Geruchsfolgen](https://pubmed.ncbi.nlm.nih.gov/26843637/)
gab den Anstoß zur Trennung von Reizidentität und Reihenfolge. Das
Experiment prüft eine Eigenschaft unserer eingefrorenen Graphen.

* A nennt den erfragten Namen, B nennt einen anderen Namen bei
  gleicher Tierkategorie. In beiden Fällen folgt dieselbe Frage.
  Wir tauschen in B die letzten beiden Silben oder ersetzen alternativ
  nur die letzte Silbe. Jeder der 48 neuen Namen hat genau eine solche
  Alternative im Test. Es gibt je 48 Fälle mit Wolf und mit Rabe.
* Wir verzweigen die [gemeinsame Ausführung](https://github.com/SirGator/NERVA/blob/d84d77c/docs/research/cell-transfer.md)
  zu vier Zeitpunkten. Die 16 Kombinationen wählen unabhängig A oder B
  für Eingangszellen, innere Zellen, Ausgangszellen und alle übrigen
  Zustände einschließlich der Spuren und Freisetzungshistorien.
* Nach jeder Intervention verarbeitet das Netz dieselben weiteren
  Reize bis zur ersten Antwort. Die beiden unveränderten Verläufe
  müssen jeweils mit der freien Ausgabe des Originalversuchs
  übereinstimmen. Eine dritte Antwort bleibt möglich. Für den
  Transfer werden nur Vergleichspaare gewertet, deren beide
  unveränderten erste Antworten korrekt sind.
* **Umschalten** bedeutet, dass der einzelne Austausch die Entscheidung
  in beiden Richtungen zur jeweils anderen richtigen Ausgabe bringt.
  **Bestimmen** verlangt darüber hinaus, dass bei jeder der 16
  Kombinationen der gewählte Ausgang der Herkunft dieser Gruppe folgt.
  Dieser Test betrifft den Sieger unter allen 67 Ausgängen. Der ganze
  Logitvektor darf sich dabei ändern.

## Alle 96 gelösten Tauschpaare bei Start 16531 nach Epoche 4

| Eingriff | Eingang schaltet | Inneres schaltet | Ausgang schaltet | Rest schaltet | Eingang bestimmt | Inneres bestimmt | Ausgang bestimmt | Rest bestimmt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Unmittelbar nach dem definierten Namen | 96 | 0 | 0 | 0 | 96 | 0 | 0 | 0 |
| Nach dem ersten Satz | 85 | 2 | 0 | 0 | 85 | 2 | 0 | 0 |
| Vor dem erfragten Namen | 80 | 5 | 16 | 0 | 80 | 0 | 0 | 0 |
| Vor dem Fragezeichen | 16 | 87 | 16 | 0 | 0 | 64 | 1 | 0 |

In 23 der letzten 96 Fälle schalten mindestens zwei Gruppen einzeln
um. Die [Lean-Rechnung](https://github.com/SirGator/NERVA_Math/blob/827bf6d/docs/context-binding.md)
zeigt, warum man diese Zahlen nicht als disjunkte Anteile addieren
darf. In insgesamt 31 Tabellen kann das Hinzufügen weiterer Gruppen
aus derselben Quelle deren Zielantwort wieder verdrängen. Die
genaue Prüfung variiert dabei jeweils nur eine Gruppe.

## Wie stabil ist der Befund?

* Bei Start 16530 lösen beide natürlichen Verläufe am Ende nur 49
  Tauschpaare. Bei diesen 49 bestimmt direkt nach dem Wort immer der
  Eingang alle Antworten. Vor dem Fragezeichen gilt das für 0 Eingangs-
  und 0 innere Fälle, aber für 17 Fälle mit Ausgangszellen. Bei
  Start 16532 ist kein Paar für diesen Test qualifiziert.
* Bei Start 16531 gelingen beim Austausch der letzten Silbe vor dem
  Training der Vertauschung 93 Paare. Nach der Umstellung bleiben 15.
  Der mediane Unterschied der Abstände zwischen genannter Eigenschaft
  und `?` fällt von 13,248 auf gerundet 0,000. Bei der Vertauschung
  beträgt er am Ende 15,564. Der Abstand wird über alle 96 Paare
  einschließlich Fehlern bestimmt.
* Die Intervention betrifft eine ausgewählte Entwicklungsbedingung.
  Mischzustände können bei natürlichem Text unerreichbar sein.
  Eine Gruppe kann bereits vor dem Schnitt auf andere Zellen gewirkt
  haben. Die Messung belegt weder einen alleinigen Speicherort noch
  eine entbehrliche Rolle der übrigen Gruppen beim Lernen.

## Daten und Prüfung

Die [Interventionen](dialog-words/suffix-finish-cells.json.gz)
enthalten die Logits der beiden Zielports sowie ID und Logit des
stärksten anderen Ports. Drei Graphen, je drei gespeicherte Stände,
zwei Kontrastarten, 96 Paare, vier Zeitpunkte und 16 Kombinationen
ergeben 110.592 erste Entscheidungen. 56,884 CPU-s und maximal
38.392 KiB RSS je Messprozess. Kein weiteres Training.

~~~sh
p=docs/benchmarks/tools/dialog_word_transfer_cells.py
d=docs/benchmarks/dialog-words
python3 -B "$p" "$d/suffix.json.gz" "$d/suffix-finish-cells.json.gz"
# Mit den lokal trainierten Graphen aus dem Versuch zur Endsilbe
python3 -B "$p" "$root/suffix.json.gz" "$root/suffix-finish-cells.json.gz" \
  --root "$root/suffix" --arm finish --epochs 2 3 4 --jobs 2 \
  --binary target/release/examples/neural_dialog
~~~
