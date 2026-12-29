# Wenn ein Buchstabe den Rechenoperator ändert

Bei **160 neuen Anforderungen an einen einzelnen Python-Ausdruck**
liefert NERVA 4, die lokale Qwen-Referenz 146 strenge Treffer mit
ausdrücklichem Ausschluss von Markdown. Schon der Wechsel von
„Markdown“ zu „markdown“ beseitigt bei diesem NERVA-Modell 89 falsche
Multiplikationen. Auch vier richtige Multiplikationsentscheidungen gehen
verloren. Die ursprüngliche Wertung bleibt unverändert.

## Vorab festgelegter Vergleich

Wir verwenden [Aufgaben und Entscheidungskriterium](dialog-instructions-protocol.md)
mit dem festgelegten NERVA-Stand aus Epoche 18 und
[Qwen3.8-27B in Q4_K_M](assistant-reference.md). Jede Gruppe enthält
32 Aufgaben mit je zwei Fassungen. Die kurze Fassung endet auf „Nur der
Ausdruck, bitte.“, die genauere auf „Nur der Ausdruck, ohne Markdown und
ohne Erklärung.“ Beide erzeugen frei bis zum Stopp oder 32 eigenen
Ausgabetokens. Der Prüfer liest den Syntaxbaum ohne Ausführung.

| Gruppe | NERVA kurz | NERVA genauer | Beide | Qwen kurz | Qwen genauer | Beide |
|---|---:|---:|---:|---:|---:|---:|
| Bekannte Bestandteile |20|4|3|28|30|28|
| Zweistellige Zahlen |4|0|0|29|30|29|
| Neue kurze Namen |0|0|0|28|29|28|
| Neue Wörter |0|0|0|26|27|26|
| Zusammengesetzte Namen |0|0|0|29|30|29|
| Gesamt |24|4|3|140|146|140|

Bei NERVA waren 14 Ausgaben innerhalb eines Paars gleich, bei Qwen
150. Beide beendeten alle 320 Antworten regulär mit gültigem UTF-8.
Bei Qwen enthalten fünf kurze Antworten einen zusätzlichen
Markdown-Rahmen um einen sonst korrekten Ausdruck. Die strenge
Auswertung verlangt alle drei Bestandteile. Sie zählt auch `betrag`
anstelle von `betrag * 1` als Fehler, obwohl die Vereinfachung für
ganze Zahlen zulässig ist. Anweisungen wie `k += 4` scheitern an der
Vorgabe eines Ausdrucks. Die Ergebnisse messen die Beherrschung dieses
engen Formats. Die Aufgaben teilen sich 32 Satzschablonen.

## Nachträgliche Diagnose im selben eingefrorenen Graphen

Der längere Hinweis fügt exakt 15 Eingabetokens hinzu. Wir verschieben
den Hinweis vor den Rechenauftrag oder ergänzen die kurze Fassung um
„Eine Zeile Python als Antwort genügt mir.“ Dieses zusätzliche Stück
erzeugt einschließlich Trennzeichen ebenfalls 15 Tokens. Pro Aufgabe
prüft das Auswertungsskript die tatsächlichen Längen. Alle Fragen
beginnen mit „Schreibe einen Python-Ausdruck.“

| Hinweis und Position relativ zum Auftrag | Tokens gesamt | Syntax lesbar | Name | Operator | Zahl | Vollständig |
|---|---:|---:|---:|---:|---:|---:|
| Kurz danach | 7665 |153|50|113|129|24|
| Kurz davor | 7665 |153|53|111|125|24|
| Genauer danach |10065|141|33|46|113|4|
| Genauer davor |10065|147|43|55|120|9|
| Kurz und Ergänzung danach |10065|156|49|94|130|19|
| Ergänzung davor, kurz danach |10065|153|48|108|130|24|

Die Zahl der Eingabeschritte allein erklärt den Einbruch nicht. Der
Graph liest „Markdown“ als acht einzelne Byte-Ports. Im gesamten
[Trainingssatz](dialog-wording.md) kommt der einzelne Port `M` in
112 Fragen vor, immer mit Multiplikation als Ziel. Das gilt auch
für `a`. Die 224 einzelnen `m` teilen sich zu gleichen Teilen auf
Modulo und Listenindex auf, die 224 `A` auf Addition und
Ganzzahldivision. Dabei geht es nur um diese Ports. In größeren
Wortstücken kann derselbe Buchstabe in anderen Aufgaben erscheinen.

Wir ändern bei gleicher Eingabelänge nur die Großschreibung der
ersten beiden Buchstaben. Der echte Tokenizer bestätigt die jeweils
eine oder zwei abweichenden Positionen für alle 160 Aufgaben.

| Schreibweise | Richtige Multiplikation von 20 | Falsche Multiplikation von 140 | Operator korrekt von 160 | Vollständig von 160 |
|---|---:|---:|---:|---:|
| `Markdown` |19|89|46|4|
| `markdown` |15|0|96|14|
| `MArkdown` |19|59|59|9|
| `mArkdown` |15|0|100|12|

Beispiel mit `y` und 2 als Operanden bei einer Addition. Der Graph
liefert bei „Markdown“ den Ausdruck `y * 2`. Der Wechsel eines Ports
verändert zahlreiche Entscheidungen im fest trainierten Modell.
Ob die einseitige Verteilung im Training die Ursache ist, erfordert
ein eigenes Trainingsexperiment. Selbst bei kleinem `m` bleiben die
meisten Ausdrücke falsch. Eine automatische Umschreibung von Eingaben
ist kein Teil des Modells.

## Messdaten und Kosten

CPU, Wandzeit des jeweiligen Prozesses einschließlich Modellstart,
maximaler Prozess-RSS in KiB. Während des Vergleichs liefen weitere
Versuche. Aus den Laufzeiten lässt sich kein zuverlässiger
Effizienzvergleich bei gleicher Qualität ableiten.

| Archiv | Fragen | Sekunden | RSS |
|---|---:|---:|---:|
| [NERVA](dialog-instructions/crossed-e18.json.gz) |320|12,42|47780|
| [Qwen](dialog-instructions/qwen.json.gz) |320|941,43|29581432|
| [NERVA, Reihenfolge und Länge](dialog-instructions/order-e18.json.gz) |640|32,22|47832|
| [NERVA, Großschreibung](dialog-instructions/case-e18.json.gz) |480|20,92|47304|

~~~sh
tools=docs/benchmarks/tools
d=docs/benchmarks/dialog-instructions
a="$d/crossed-e18.json.gz"
python3 -B "$tools/dialog_instructions.py" "$a"
python3 -B "$tools/dialog_instructions.py" "$d/qwen.json.gz"
python3 -B "$tools/dialog_instruction_order.py" "$a" "$d/order-e18.json.gz"
python3 -B "$tools/dialog_instruction_case.py" "$a" "$d/case-e18.json.gz"

# Optional mit lokalem Trainingssatz und kompiliertem neural_dialog
python3 -B "$tools/dialog_instruction_case.py" "$a" "$d/case-e18.json.gz" \
  --check-ports "$WORDING/crossed-16463/train.tsv"
~~~

Der [Buchstabenversuch](dialog-identifiers-protocol.md) prüft
separat, ob sich neue Namen aus einzeln trainierten Zeichen bilden lassen.
