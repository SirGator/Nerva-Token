# Prüfplan für die Kombination zweier einzeln geübter Hinweise

In den drei Entwicklungsstarts erreichte die seltene Wiederholung
der Grundaufgabe 309 von 396 vollständig gelösten Gruppen der
ungeübten Kombination. Wir prüfen, wie viel bei neuen Starts bleibt
und welchen Anteil daran die Reihenfolge hat.

20 Starts von 16728 bis 16747. Pro Start zwei getrennte Lernwelten
mit vertauschter Bedeutung der Kategorien M und N. Gleiche
Initialisierung, Namen, Reihenfolge und Eingabe in beiden Welten.
Alle Bedingungen verwenden 4.896 Updates zu je 24 Folgen und die
feste direkte Architektur des [vorherigen Vergleichs](dialog-words-category-pairs.md).
Die ersten 2.448 Updates enthalten nur K mit verschiedenen Werten.
Danach kommen alle Belegungen der geübten Familien vor.

| Arm | Letzte 2448 Updates |
|---|---|
| Basis | Abwechselnd L und R, je 1224 Batches |
| Verteilt | 102 Wiederholungen von K, elfmal L und R abwechselnd, K |
| Block | Dieselben 204 K-Batches zuerst, dann dieselben 2244 L/R-Batches |
| Zufall | Genau die Batches von Verteilt in einer reproduzierbaren Permutation |
| Gemeinsam | Positive Kontrolle mit K, L, R und T zu je 612 Batches |

K verwendet nur X/Y, L nur am ersten, R nur am zweiten Namen M/N.
T kombiniert M/N an beiden Positionen. Nur die positive Kontrolle
übt T. Beide Testnamen fehlen in allen Lernfolgen, auch mit
umgekehrter Silben- bzw. Buchstabenreihenfolge.

**Primär** vergleichen wir Verteilt und Block. Alle acht Antworten
je Namenspaar müssen in beiden Welten vollständig stimmen. Wir
fordern mindestens 660 zusätzliche vollständige T-Gruppen von
2.640, eine Verbesserung bei mindestens 14 der 20 Starts und
mindestens 2.376 vollständige Gruppen in jeder der beiden
geübten Familien L und R bei Verteilt. Die Reihenfolge innerhalb
von K und innerhalb der gemischten Folge L/R bleibt gleich.

**Sekundär** prüfen wir Verteilt gegen Basis. Gleiche Schwellen,
aber bei anderer Verteilung der Lernbeispiele. Zur Einordnung
berichten wir zusätzlich die Leistung mit zufälliger Reihenfolge
und nach direkter Übung von T. Die Zahl der Starts mit mindestens
100 vollständigen T-Gruppen von 132 dient als Maß für die
Zuverlässigkeit. Wir bezeichnen die Übertragung nur dann als
zuverlässig, wenn dies bei mindestens 16 von 20 Starts gelingt.
