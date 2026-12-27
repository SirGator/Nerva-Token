# Wie weit muss sich ein Reiz bis zur Ausgabe ausbreiten?

Im Startgraphen laufen alle Wege von einem Eingabeneuron zu einem
Ausgabeneuron über mindestens eine Zwischenzelle. Bei synchroner
Aktualisierung wirkt ein neuer Reiz frühestens nach dem dritten
Schritt auf die Ausgabe. Die ersten beiden Schritte können im
laufenden Graphen noch von früheren Reizen abhängen. In der
[Zwei-Orte-Aufgabe](direct-binding-protocol.md) folgt nach dem
entscheidenden Wort „Tor“ oder „Bach“ immer „her“. Eine kürzere
Periode könnte also genügen, um das richtige Verb zu bestimmen.
Gleichzeitig verkürzt sie den Abstand zwischen der ersten Ortsangabe
und dem späteren Verb in physischer Netzwerkzeit.

## Kontrolle bei festen Beispielen

Wir variieren zunächst ausschließlich die Zahl der Rechenschritte
pro Eingabetoken von vier auf zwei, drei oder sechs. Der Eingangsreiz
ist über die ganze Periode gleich stark. Damit ändern sich auch der
gesamte Antrieb je Token, die Zahl möglicher lokaler Schreibereignisse
und der Rechenaufwand. Es gibt keine Rücksetzung beim Auslesen und
keine zusätzliche Anweisung zum Schreiben.

Jede Variante verwendet die vorab definierte
[Reihenfolge kurz vor lang](direct-binding-course-protocol.md),
1.000 Zellen, 16.000 Synapsen, Verbgewicht 8, 3.072 Updates und 344.064
Ziele. Wir vergleichen am Entwicklungsstart 14701 auf der CPU mit dem
bereits vorliegenden Vier-Schritt-Lauf. Die drei Phasen, Startgewichte,
Reihenfolge der Trainingsbeispiele und die 192 Validierungsfragen
sind identisch. Wir berichten die Zahl der Trainingsschritte in
Netzwerkzeit, den Verlust der beiden Verben und die vollständigen
freien Antworten. Die kurze Diagnose und die Prüfung ohne neue
Spuren bleiben sekundär. Es gilt dieselbe Replikationsgrenze von
68 aus 96 tatsächlich umgedrehten richtigen Antwortpaaren.

Der Versuch prüft feste Zeitabstände. Er entscheidet noch nicht über
den Vorteil einer adaptiven Verarbeitungstiefe nach H106.

[Ergebnisse und Verzögerungsbeweis](direct-binding-period.md)
