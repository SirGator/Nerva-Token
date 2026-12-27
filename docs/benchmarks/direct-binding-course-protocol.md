# Lernt das Netz, eine Nachfrage dem passenden Tier zuzuordnen?

Die [verkürzte Aufgabe](direct-binding-cross-protocol.md) führt bei der
ersten freien Entscheidung 93-mal zum richtigen Tier und 93-mal zum Tier
am anderen Ort. Die Frage ist, ob der direkte Graph beide Tiere über
den Zwischensatz hinweg behalten und der richtigen Nachfrage zuordnen
lernt. Wir ändern zunächst die Lernfolge und die Anordnung der Mini-Batches.

## Reihenfolge bei gleichen Beispielen

Jeder Abschnitt umfasst alle 6.144 Kombinationen aus den 96
Trainingspaaren, den 16 Satzrahmen und vier Reihenfolgen genau
einmal. Die kurze Fassung entfernt nur den mittleren Satz. Das
Vokabular bleibt unverändert. Wir verwenden die gleiche Mischung
wie bei der vollständigen Kreuzung und einen zweiten Shuffle mit dem
fortgesetzten Zufallsstrom. In zwei Abschnitten mit 3.072 Updates
wechseln die Lernraten nach 768 und nach 1.536 Updates. Wir zählen
jedes Ziel einmal. Die beiden Verben haben Gewicht 8 im Loss.

| Reihenfolge | Erster Abschnitt | Zweiter Abschnitt | Ziele |
|---|---|---|---:|
| long-long | vollständig | vollständig | 380.928 |
| short-long | kurz | vollständig | 344.064 |
| long-short | vollständig | kurz | 344.064 |
| mixed | abwechselnd kurze und lange Batches | weiter abwechselnd | 344.064 |

Für mixed verwenden wir exakt die kurzen und langen Batches von
short-long und verschränken sie ohne weitere Permutation. In long-short
tauschen wir dieselben beiden Listen als Ganzes. Für long-long
verwenden wir die ungekürzte Fassung für beide Abschnitte. Der
erste Vergleich prüft die Trainingsdauer, der zweite die Reihenfolge.

## Kontrast der Nachfragen

Ein weiterer Durchgang von short-long hält die beiden Nachfragen
derselben Szene direkt nebeneinander, zwei Szenen pro Batch. Die
Eingabereihenfolge kann innerhalb des Batches variieren. Beim ersten
Verb vergleichen wir einmal die gewichtete normale Kreuzentropie und
einmal zusätzlich den Unterschied zur vertauschten Zuordnung. Für
die Logits z und w zweier Nachfragen mit Zielen a und b verwenden wir

\[
m = (z_a-z_b) - (w_a-w_b),\qquad L_{P} = \log(1+\exp(-m)).
\]

Das Zusatzgewicht ist 8 je Paar mit verschiedenen Zielen. Gleiche
Ziele liefern keinen Kontrast und tragen nur zur Kreuzentropie bei.
Die Summe aller Gewichte normiert den Gradienten. Der Kontrast bleibt
auf das Training beschränkt. Der laufende Graph bekommt pro Reiz
genau ein Token. Für die spätere Auswahl ist die alleinige Abfrage
maßgeblich. Eine korrekte Zuordnung im Vergleich zweier Szenen
garantiert noch keine korrekte Einzelausgabe.

## Entscheidung

Wir verwenden zunächst die unveränderten 1.000 Zellen, 16.000
Synapsen, Start 14701 sowie dieselben 192 vollständigen
Validierungstexte. Primär zählen die 96 Paare mit beiden frei
erzeugten Fortsetzungen. Sekundär zählen die vollständigen Antworten
und die mittlere Verb-NLL. Die kürzere Diagnostik, die bekannten
Paare und das Abschalten der Schreibvorgänge fließen nicht in die
Auswahl ein. Die Schwelle für eine Replikation bleibt 68 von 96.
Die Testpaare bleiben bei Verfehlung zurückgehalten.

[Ergebnisse der sechs Lernfolgen](direct-binding-course.md)
