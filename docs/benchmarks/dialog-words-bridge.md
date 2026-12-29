# Seltene Wiederholung und Übertragung auf ungeübte Kategorienpaare

Eine kleine Änderung der Lernfolge ermöglicht in drei
Entwicklungsstarts die Übertragung auf eine **nie gemeinsam geübte
Kombination**. Bei gleicher Trainingsdauer steigt der Anteil
vollständig richtiger Gruppen von 0/396 auf 309/396. Die
[unabhängige Prüfung](dialog-words-bridge-check.md) mit 20 neuen
Starts bestätigt den Vorteil gegenüber einem Block mit denselben Batches.

## Versuchsaufbau

Bei der [vorigen Aufgabe](dialog-words-category-pairs.md) war die
Kombination T ungeübt geblieben. Zur Erinnerung dient dieses Beispiel
für die Lernwelt, in der X und M zum gleichen Antwortzeichen führen.

| Familie | Erster Hinweis | Zweiter Hinweis | Frage |
|---|---|---|---|
| K | X/Y | X/Y | `ABX\|CDY?CD` |
| L | M/N | X/Y | `ABM\|CDY?CD` |
| R | X/Y | M/N | `ABX\|CDN?CD` |
| T | M/N | M/N | `ABM\|CDN?CD` |

Die Eingaben sind in zwei Lernwelten identisch. Nur die erlernte
Bedeutung von M und N wechselt. In jeder Welt entstehen separate
Graphen ab identischem Start. Beide Testnamen fehlen jeweils komplett.
Eine Gruppe verlangt alle acht Antworten in beiden Welten samt Punkt.
Eine beidseitig richtige Frage verlangt die richtige Antwort in
beiden Welten auf dieselbe Eingabe.

Nach 2.448 Updates nur mit unterschiedlichen X/Y folgen 2.448
Updates mit allen Belegungen der ausgewählten Familien.
Bei der seltenen Wiederholung verwenden wir die zyklische Folge
K, elfmal L und R im Wechsel, K. Das sind 204 K-Batches oder
1/12 der zweiten Hälfte. Zwischen den 102 Zyklen liegen jeweils
zwei K-Batches nebeneinander. Nur die letzte Kontrolle übt T.
Der Graph bekommt keine Information über die Familie.

## Ergebnisse auf je 396 neuen Namenspaaren

| Letzte Hälfte | K | L | R | T | T-Fragen beidseitig / 3168 |
|---|---:|---:|---:|---:|---:|
| L/R ohne K, früherer Versuch |0|370|376|0|2177|
| K selten, Anteil 1/12 |381|381|382|309|3018|
| K zu 1/4 |382|378|384|153|2859|
| K zu 1/3, zyklisch |375|369|371|121|2674|
| K zur Hälfte |383|384|383|215|2825|
| K zu 1/3, dieselben Namen innerhalb des Batches |382|383|377|256|2971|
| K zu 1/3, Batches gemischt |384|382|383|300|3023|
| K zu 1/3, K zuerst |14|373|376|27|2447|
| K zu 1/3, K zuletzt |384|3|0|0|739|
| K zu 1/3, zyklisch ohne Schreiben |381|380|379|206|2856|
| Direkte Übung K/L/R/T |382|381|381|379|3114|

Bei einem Drittel K sind die Batches für zyklisch, gemischt, K zuerst
und K zuletzt bis auf ihre Reihenfolge gleich. Bei der Variante mit
gleichen Namen enthalten die Batches je acht Fälle aus K, L und R
für dasselbe Paar. Hier sind nur die Einzelfälle identisch.
Es gibt keine monotone Beziehung zwischen dem Anteil von K und der
Übertragung. Ein einzelnes Optimum folgt daraus nicht.

## Warum genügt die Kenntnis aller drei Familien nicht?

Wir prüfen jede erste Antwort erneut am eingefrorenen Graphen.
Jetzt bleibt die Bedeutung pro Name bei einer Ersetzung gleich.
In Welt 12 ersetzen wir X durch M und Y durch N. In Welt 21
ersetzen wir X durch N und Y durch M. Dadurch lautet das richtige
Antwortzeichen innerhalb einer Vierergruppe immer gleich.

Seien \(k,l,r,t\) die Vorsprünge dieses Zeichens vor dem anderen
Antwortzeichen. Als additive Schätzung ergibt sich
\(\hat t=l+r-k\). Der Rest \(t-\hat t\) beschreibt die Wechselwirkung
der beiden Änderungen. [Lean](https://github.com/SirGator/NERVA_Math/blob/main/docs/context-binding.md)
zeigt, wie groß der geschätzte Vorsprung sein muss, wenn der Betrag
der Wechselwirkung begrenzt ist. Hier messen wir den Rest erst im
Nachhinein. Der Wert geht zu keinem Zeitpunkt in die Erzeugung ein.

Die folgende Tabelle zählt die beiden Welten getrennt. K, L und R
müssen zuerst jeweils das richtige Zeichen vor allen 14 Konkurrenten
gewählt haben. Die Fehler beziehen sich auf die anschließende T-Frage.
In den vier dargestellten Varianten gewann in T immer eines der
beiden Antwortzeichen. Die mittlere Spalte teilt die Fehler danach
auf, ob bereits die additive Schätzung einen Fehler nahelegt.

| Variante | Erste drei richtig / 6336 | Fehler in T, davon bei \(\hat t \le 0\) | Fehler trotz \(\hat t > 0\) | Davon Konflikt, zweiter Name |
|---|---:|---:|---:|---:|
| Selten |6241|116, davon 5|111|92|
| Drittel zyklisch |6235|437, davon 20|417|394|
| Drittel gemischt |6256|120, davon 3|117|99|
| K/L/R/T |6272|3, davon 2|1|1|

Bei identischem Beispielbestand verringert die Mischung die Zahl der
Fehler trotz positiver Schätzung von 417 auf 117. Die meisten davon
treten bei der Frage nach dem zweiten Namen auf. Das ist eine
Zerlegung des Ausgangssignals. Sie identifiziert noch keine
verursachende Zelle oder Synapse.

Für K zuletzt gewinnt in T bei 3.274 von 6.336 ersten Entscheidungen
ein drittes Zeichen. Der reine Vergleich der Zeichen 1 und 2 wäre
hier irreführend. Der Prüfer speichert zu beiden Logits auch den
höchsten übrigen Logit samt Portnummer und gleicht jeden Sieger mit
der ursprünglichen freien Antwort ab. Die vollständige Bewertung
oben benutzt beide Zeichen der Antwort.

## Aufwand und Kontrolle

[Alle Antworten und Trainingsverläufe](dialog-words/category-bridge.json.gz)
und [erste Ausgabeentscheidungen](dialog-words/category-margins.json.gz).
60 Graphen, Starts 16530 bis 16532, je 62 Zellen und 1.149 Synapsen.
Pro Lauf 4.896 Updates, 117.504 Folgen, 235.008 Zielzeichen,
1.292.544 Übergänge und 1.527.552 Takte. Insgesamt 1.723,06 CPU-s
Training, 799,61 CPU-s Prüfung und 1,12 CPU-s Export. Maximaler RSS
78.296 KiB je Prozess bei bis zu drei parallelen Läufen. Das zusätzliche
Abspielen von 253.440 Fragen dauerte 31,57 CPU-s bei bis zu zwei
parallelen Prozessen und 65.516 KiB maximalem RSS pro Prozess.

~~~sh
tools=docs/benchmarks/tools
d=docs/benchmarks/dialog-words
python3 -B "$tools/dialog_word_category_bridge.py" "$d/category-bridge.json.gz"
python3 -B "$tools/dialog_word_category_transfer.py" "$d/category-bridge.json.gz" "$d/category-margins.json.gz"
python3 -B -m unittest discover -s "$tools" -p test_dialog_word_category_transfer.py
cargo build --release --locked --example neural_dialog --features checkpoint
root=$(mktemp -d)
bin=target/release/examples/neural_dialog
python3 -B "$tools/dialog_word_category_bridge.py" "$root/train.gz" \
  --binary "$bin" --train "$root/run" --jobs 3
python3 -B "$tools/dialog_word_category_transfer.py" "$root/train.gz" "$root/logits.gz" \
  --binary "$bin" --root "$root/run" --jobs 2
~~~
