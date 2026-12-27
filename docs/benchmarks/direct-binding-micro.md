# Zwei Tiere im selben Satzrahmen

Das Netz lernt die beiden Einzelaufgaben schnell. Die schwierige Stelle ist die gemeinsame Auswahl. Bei regulärem Training mit stärker gewichteten Tierverben gelingen in einem festen Ortsablauf **4 von 4 ersten Antworten**, bei gleichzeitig wechselnder Satzfolge **6 von 8**. Wenn ausschließlich der erste Laut trainiert wird, sinken die entsprechenden Ergebnisse auf 2 von 4 und 4 von 8. Alle Werte beziehen sich auf einen Trainingsstart und denselben Satzrahmen. Die jeweils richtige Zelle muss alle 108 Alternativen strikt übertreffen.

| Trainierte Unterscheidung | Nur erster Laut | Ganze Sätze | Kleinste Logitdifferenz, ganze Sätze | Zusätzlicher Zwischensatz | Ohne Spurenschreiben |
|---|---:|---:|---:|---:|---:|
| Letztes Ortswort | 2/2 | 2/2 | +7,947 | 2/2 | 2/2 |
| Tierreihenfolge bei fester Frage | 2/2 | 2/2 | +8,009 | 1/2 | 2/2 |
| Beide Fragen bei fester Satzfolge | 2/4 | 4/4 | +0,976 | 1/4 | 4/4 |
| Vertauschte Orte bei fester Tierfolge | 3/4 | 4/4 | +0,271 | 2/4 | 4/4 |
| Alle acht Fälle | 4/8 | 6/8 | −0,199 | 3/8 | 6/8 |

Die letzten beiden Spalten sind getrennte Eingriffe am ganzsatztrainierten Netz. Der Einbruch beim Einschieben von sechs Tokens ist auch bei den vollständig angepassten Vierergruppen sichtbar. Unveränderte Trefferzahlen ohne Schreiben belegen keinen identischen internen Zustand. Die vollständigen Zeilen enthalten andere Lernziele, darunter die zweite Antwort. Diese Messung isoliert daher noch nicht, welches zusätzliche Ziel hilft.

Je 512 Updates. Bei alleinigem Ziel erster Laut sind es 32.768 verarbeitete Übergänge, davon 2.048 mit positivem Verlustgewicht. Bei ganzen Sätzen sind es 51.200 mit positivem Gewicht. Drei Schritte pro Übergang. Die zehn CPU-Läufe benötigen zusammen 313,9 Prozesslaufsekunden bei maximal 22.604 KiB RSS je Prozess.

[Versuchsplan](direct-binding-micro-protocol.md) · [Rohdaten zu allen acht Zeilen](direct-binding-micro.tsv) · [Trainingscode](../../examples/neural_signal/binding/micro.rs)

~~~bash
python3 -B docs/benchmarks/tools/direct_micro.py --jobs 4
python3 -B docs/benchmarks/tools/direct_micro.py --report docs/benchmarks/direct-binding-micro.tsv
~~~
