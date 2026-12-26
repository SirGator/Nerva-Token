# H70-H · Zusatzkontrolle mit vertauschten Füllfolgen

Nach dem Abschlusstest lag die vollständige Trefferquote für OpenRead
bei Länge 64 in A bei 34,66 % und in B bei 16,83 %. Die Gruppen
unterscheiden sich in den Graphinitialisierungen und den Füllfolgen.
Wir untersuchen diese Differenz explorativ. Das Ergebnis der
[Hauptprüfung](h70-multigraph-protocol.md) bleibt bestehen.

Wir wiederholen die fünf Arme mit unveränderten Parametern, Köpfen und
Testbelegungen. Die Initialisierungen 1501 bis 1510 erhalten diesmal
die Füllseeds 1607 und 1609. Die Initialisierungen 1521 bis 1530 erhalten
1601 und 1603. Die Zähler bei Länge null und bei gelöschter Spur müssen
für denselben Graphen mit der Hauptprüfung übereinstimmen.

Für OpenRead und Multi berichten wir bei Länge 64 die vier Kombinationen
von Graphgruppe und Füllfolgenpaar. Bei gleicher Gruppe vergleichen wir
beide Füllfolgenpaare, bei gleichem Füllfolgenpaar beide Gruppen.
Wir berichten außerdem die Trefferquote pro Füllseed über alle 20
Initialisierungen. Vier feste Folgen erlauben keine Aussage über die
Häufigkeit dieser Effekte auf beliebigen Texten.
