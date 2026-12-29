# Reagiert die Ausgabe auf 1975 statt 1957?

**Kein einziges vollständig gelöstes Paar mit einer originalen
Entwicklungsfrage.** Das gilt für alle vier Netze, selbst wenn außer
der Frage nur ein kurzer Satz mit der künstlichen Zahl übrig ist.
Das auf kurze Kopieraufgaben trainierte Netz löst dagegen 42 von
45 Paaren bei unmittelbarer Ausgabe und 35 bei einer festen Frage.

## Ziffern in beiden Richtungen tauschen

Wir haben die [vorher festgelegten 45 Paare](german-swap-protocol.md)
aus je zwei verschiedenen Ziffern mit `19` davor benutzt. In einem
Absatz sind alle Jahreszahlen durch dasselbe künstliche Jahr ersetzt.
Die Texte aus der [GermanQuAD-Entwicklungsmenge](german-years-protocol.md)
können dadurch inhaltlich falsch werden. Wir untersuchen lediglich
die Wirkung der Reihenfolge. Die 95 regulären Testfragen bleiben
bis zu einer Prüfung mit einem geeigneten Kandidaten reserviert.

| Training | Rahmen | Korrekt von 90 | Beide richtig von 45 | Ausgabe geändert von 45 |
|---|---|---:|---:|---:|
| [Nur Kopieren](german-swap/order-mixed.json.gz) | Direkt |87|42|45|
| | Feste Frage |77|35|36|
| | Originalfrage, ein Satz |0|0|0|
| | Originalfrage, Absatz |0|0|0|
| [Nur Absätze](german-swap/adam.json.gz) | Direkt |0|0|0|
| | Feste Frage |0|0|0|
| | Originalfrage, ein Satz |1|0|2|
| | Originalfrage, Absatz |0|0|0|
| [Gemischte Übungen](german-swap/lessons-mixed.json.gz) | Direkt |6|0|32|
| | Feste Frage |0|0|13|
| | Originalfrage, ein Satz |2|0|12|
| | Originalfrage, Absatz |1|0|3|
| [Gestufte Übungen](german-swap/lessons-staged.json.gz) | Direkt |31|8|43|
| | Feste Frage |3|0|16|
| | Originalfrage, ein Satz |14|0|5|
| | Originalfrage, Absatz |3|0|1|

Die geforderten 23 Paare bei Originalfragen in **beiden** Längen
sind klar verfehlt. Bei der Auswertung fiel auf, dass der gestufte
Lauf im kurzen Satz häufiger einzelne richtige Antworten als
geänderte Ausgaben zeigt. In 12 der 45 Paare generiert er in
beiden Richtungen dasselbe der zwei möglichen Jahre. Das erklärt
12 der 14 Einzeltreffer. Beispielhaft wird für `1902` und `1920`
jeweils `1920` erzeugt. Die beiden restlichen Treffer ergeben
ebenfalls kein vollständiges Paar. Diese Fehleranalyse ist explorativ.

Im Absatz entfallen beim gestuften Lauf alle drei Einzeltreffer auf
solche unveränderten Ausgaben. Das reine Kopiermodell stoppt in
beiden Rahmen mit Originalfragen sofort bei allen 180 Eingaben.
Der Wechsel von der festen zur Originalfrage verändert Anweisung,
Wortschatz und Abstand zur Ausgabe gleichzeitig. Wir können daraus
keine isolierte Ursache ableiten.

## Welchen Unterschied sieht man vor der dritten Ziffer?

Im zweiten Durchgang geben wir die gemeinsamen Anfangsziffern `19`
vor. Es zählt bei jedem Paar, ob **beide** folgenden korrekten
Ziffern den ersten Rang erreichen. Wir löschen dabei an der Grenze
vor der Antwort in getrennten Durchgängen entweder die synaptischen
Spuren oder die Zellaktivität einschließlich der lokalen
Freigabebereitschaft. Die störungsfreien und die veränderten Graphen
verwenden dieselben Langzeitparameter.

| Lauf und Rahmen | Unverändert | Nur Zellzustand | Nur Spuren |
|---|---:|---:|---:|
| Nur Kopieren, direkt |45|45|0|
| Nur Kopieren, feste Frage |36|34|0|
| Nur Absätze, alle vier Rahmen einzeln |0|0|0|
| Gemischt, direkt |13|11|0|
| Gemischt, feste Frage |1|0|0|
| Gemischt, Originalfrage mit Satz |3|0|0|
| Gestuft, direkt |28|28|0|
| Gestuft, feste Frage |1|0|0|

In allen übrigen Rahmen liegen alle drei Zähler bei null. Bei
vollständigem Reset ist die gerichtete Änderung der Logits in
**720 von 720** Vergleichen exakt null. Dass Spuren allein kein
Paar an die Spitze bringen, schließt ihren Beitrag während der
Verarbeitung der Frage nicht aus. Ebenso wenig beweist eine
messbare Verschiebung der Logits eine korrekte Antwort. Beim
gestuften Graphen verschiebt sich der relative Logit bei direkter
Ausgabe in allen 45 Paaren in die richtige Richtung, nur acht
vollständige Paare werden frei gelöst.

## Laufzeiten und Reproduktion

Jeder CPU-Prozess arbeitet auf einem Kern. Die vier Modelle liefen
parallel zu einem weiteren Training. Pro Modell wurden 360 freie
Ausgaben und 1.440 Einzelentscheidungen gemessen. Speicherwerte
sind das Maximum des jeweiligen Kindprozesses.

| Modell | Generieren s | Einzelentscheidungen s | Max. RSS beider Prozesse in KiB |
|---|---:|---:|---:|
| [Kopieren, gemischt, 48 Epochen](dialog-year-order.md) |62,01|246,29|194284|
| [Absätze, AdamW](german-year-bias.md) |87,67|344,90|197436|
| [Gemischt](german-lessons.md) |71,51|280,49|192880|
| [Gestuft](german-lessons.md) |86,89|342,09|200416|

Die vier Modelle hatten unterschiedliche Trainingsbedingungen.
Innerhalb der [beiden Übungen](german-lessons.md) ist die Reihenfolge
bei gleicher Gesamtmenge variiert. Der Versuch mit dem reinen
Kopiermodell verwendet eine kürzere Tokenzerlegungstabelle und
einen anderen Startgraphen. Die aggregierten Prüfungen sind ohne
lokale Texte und Modellgewichte reproduzierbar.

~~~sh
for f in docs/benchmarks/german-swap/*.json.gz
do
  python3 -B docs/benchmarks/tools/german_year_swap.py "$f"
done
~~~

Die [Folgeanalyse](german-sensitivity.md) misst zusätzlich, wie stark
der Fehler der nächsten Ziffer auf kleine Änderungen der Reize reagiert.
