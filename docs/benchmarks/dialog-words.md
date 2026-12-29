# Wie entwickelt sich die Fähigkeit, einen unbekannten Namen zu verwenden?

**Einzelzeichen gelingen, ihr Abschluss und ihre Kombination hängen
stark von der Lernerfahrung ab.** In den 84 Rechnungen des
[vorab festgelegten Vergleichs](dialog-words-protocol.md) erreicht
keine der beiden gemeinsamen Trainingsformen am Ende das Ziel für
neue Namen. Die einzelnen Lernstände geben Aufschluss darüber, an
welcher Stelle die Antwort scheitert.

## Zeichen, Reihenfolge und Ende

Die folgenden Zahlen zählen exakte freie Fortsetzungen samt Punkt.
Die Trainingsblöcke folgen in der ersten Variante der Reihenfolge
der Aufgaben. Die zweite verwendet in jedem Startgraphen genau
dieselben 1.530 Batches in gemischter Reihenfolge. Die dritte
Spalte je Aufgabe betrachtet den Zeitpunkt direkt nach dem gerade
passenden Block. Die separaten Graphen üben nur die jeweilige Aufgabe
und verteilen ihre Phasen auf 306 Updates.

| Aufgabe | Fälle | Direkt nach Block | Am Ende aller Blöcke | Gemischt am Ende | Nur diese Aufgabe |
|---|---:|---:|---:|---:|---:|
| Zeichen |72|72|3|72|72|
| Geübter Name |216|179|0|51|16|
| Neuer Name |144|45|0|38|27|
| Stelle im geübten Namen |432|428|4|235|314|
| Stelle im neuen Namen |288|182|3|166|163|
| Auswahl aus zwei neuen Namen |3168|48|0|179|92|
| Kennzeichnung eines neuen Namens |12672|4531|4531|8559|9507|

Nach dem Wechsel von Einzelzeichen zu Namen sind **alle 72 ersten
Zeichen richtig**, aber kein einziges Mal folgt der Punkt. Der Graph
16530 erzeugt zum Beispiel `AA` auf `A?`. Die alte Reaktion wurde
verändert. Aus null vollständig richtigen Antworten lässt sich hier
kein Verlust der Buchstabenunterscheidung ableiten.

Beim Kopieren trifft die Blockvariante direkt nach dem zweiten
Abschnitt das erste Zeichen bei 216/216 bekannten und 116/144 neuen
Namen. Beide Richtungen einschließlich Punkt gelingen bei 87/108
bekannten, aber nur 5/72 neuen Umkehrpaaren. Nach dem dritten
Abschnitt sind noch 41/216 und 6/144 einzelne Namen vollständig
richtig. Die gemischte Variante erzeugt am Ende 117/144 richtige
Anfänge und 38 vollständige neue Namen, jedoch kein vollständiges
Umkehrpaar. Keiner der zwölf Graphen erreicht fünf von sechs.
Auch für Auswahl und Zuordnung gelingen am Ende in beiden Varianten
keine vollständigen neuen Gruppen.

## Ein Wort ohne Kontext, ein Name mit Zuordnung und eine bekannte Regel

* **Ohne Zuordnung.** Die Frage `?AB` lässt offen, ob `1.` oder
  `2.` richtig wäre. Beide Möglichkeiten haben hier dasselbe Gewicht.
  Eine konkrete Ausgabe könnte höchstens eine der beiden treffen.
  Wir verwenden diese Kontrolle unabhängig von der Lernbewertung.
* **Mit Zuordnung.** Bei `AB1|CD2?AB` ist `1.` richtig. Bei
  `AB2|CD2?AB` muss sich die Antwort ändern. Die getrennt trainierten
  Graphen erzielen 9.507/12.672 Treffer, fast genau 75 Prozent.
  12.333-mal entspricht die Antwort der letzten Kennzeichnung. Bei
  verschiedenen Kennzeichnungen treffen sie den zweiten Namen
  3.000/3.168-mal und den ersten nur 171/3.168-mal. Sie bestehen
  keine der 1.584 vollständigen Achtergruppen.
* **Mit bekannter Regel.** Um `AB?` mit `AB.` fortzusetzen oder
  bei `AB2` das B auszugeben, muss der Graph keine Eigenschaft
  von AB kennen. Die beiden Operationen unterscheiden sich bereits
  im ersten gemeinsamen Modell stark.

Der [Lean-Beweis zur Zuordnung](https://github.com/SirGator/NERVA_Math/blob/main/docs/context-binding.md)
zeigt, warum 75 Prozent auch ohne Nutzung der Frage erreichbar sind.
Bei 89 der 1.584 Gruppen erreicht die isolierte Zuordnung sieben
Treffer, bei der gemischten Variante 120 Gruppen. In diesen Fällen
reicht die einfache Regel mit der letzten Kennzeichnung als Erklärung
nicht aus. Die Messung belegt weder sichere Rollenbindung noch das
Verständnis eines natürlichen Wortes.

## Reproduktion

[Prüfdaten und Lernkurven](dialog-words/first.json.gz). Je 12
Startgraphen, 16530 bis 16541, je sieben Rechnungen. Immer 38
Neuronen und 382 Kanten. Bei gemeinsamem Lernen je 36.720 Beispiele,
227.664 Übergänge und 88.128 überwachte Positionen einschließlich
Punkt. Die fünf einzelnen Läufe pro Graph verwenden zusammen dieselbe
Zahl an Beispielen. Jedes Ergebnis ist mit dem gewöhnlichen
`raw`-Modus an einem eingefrorenen Graphen erzeugt. Die Messung
endet nach der erwarteten Zeichenzahl. Die Regel zur Bewertung
kennt den Zieltext, der Graph sieht nur den Eingabestrom und seine
eigenen Folgereize. Ein Punkt ist hier selbst ein Token. Die
Messung überprüft keinen späteren Ruhezustand.

Die 84 Trainingsprozesse benötigten zusammen 218,10 CPU-Sekunden
und die 180 Auswertungen 111,29. Für den Export aus den
Zwischenständen kamen 0,24 CPU-Sekunden hinzu. Größter gemeldeter
Prozess-RSS 59.992 KiB, bis zu fünf parallele CPU-Läufe. Der
Auswerter gibt je Aufgabe die Treffer am Anfang, für die ganze
Antwort und für vollständige Gruppen aus. In Klammern steht die
Zahl der Graphen mit mindestens 80 Prozent vollständigen Gruppen.

~~~sh
tools=docs/benchmarks/tools
python3 -B "$tools/dialog_word_steps.py" docs/benchmarks/dialog-words/first.json.gz
cargo build --release --locked --example neural_dialog --features checkpoint
bin=target/release/examples/neural_dialog
root=$(mktemp -d)
python3 -B "$tools/dialog_word_steps.py" "$root/first.gz" --train "$root/run" --binary "$bin"
printf '2\t413f\n' | "$bin" raw "$root/run/ordered/16530/2.nvt"
~~~

Die [Folgeexperimente](dialog-words-development.md) untersuchen
den Abschluss einer Antwort und die Vielfalt der Namen. In der
[unabhängigen Prüfung](dialog-words-speed.md) gelingt schließlich
die Übertragung der Kopierregel auf neue Zweierfolgen.
Der [Vergleich von Reizdauer und Antwortzeit](dialog-words-timing.md)
trennt die Wirkung der letzten Eingabe von der gemeinsamen Übung
und dem strukturellen Wachstum.
Die [Prüfung der Eigenschaftsbindung](dialog-words-binding.md)
zeigt die Wirkung früher Konfliktbeispiele bei Namen aus einem Zeichen.
