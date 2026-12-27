# Wirken die jüngste Eingabe und ihre Vorgeschichte gemeinsam?

Nach dem [Verlaufstausch](direct-history.md) bleibt vor allem die
Nutzung kurzer Zusammenhänge zu klären. Wir untersuchen bei den
gleichen eingefrorenen Buchmodellen, wie viel eine Wechselwirkung
zwischen dem jüngsten Token und allem davor zur Qualität beiträgt.
Das Experiment ändert keine Trainingsparameter und erzeugt keine
zusätzlichen Verbindungen im Modell.

## Vollständig gekreuzte Kontexte

Für jedes der drei Validierungsbücher pg12, pg45 und pg36 betrachten
wir in allen 256 Blöcken die Zielpositionen 12, 17 und 22. Wir bilden
je 32 Gruppen zu acht Blöcken. Die Indizes einer Gruppe sind
g + 32i mit 0 ≤ i < 8. Innerhalb der Gruppe kombinieren wir jede
Vorgeschichte i mit jedem unmittelbar vor dem Ziel stehenden Token j.
Duplikate bleiben mit ihrer ursprünglichen Häufigkeit enthalten.
Die Zeit seit dem Start ist in jedem Vergleich gleich.

Für jede der 64 Kombinationen laufen die neuronalen Zustände vom
ersten bis zum letzten Eingabewort fort. Die richtige Fortsetzung
wird erst bei der Auswertung verwendet. Wir wiederholen die Prüfung
bei ausgeschalteten Schreibvorgängen. Die vier Häufigkeitsmodelle
der Bücherstudie liefern Kontrollen mit genau denselben Kombinationen.

## Auswertung

Für jeden Ausgang ziehen wir von den Logits den Mittelwert über die
Ausgänge an diesem Punkt ab. Bei Häufigkeitsreferenzen verwenden wir
entsprechend zentrierte logarithmierte Wahrscheinlichkeiten. Sei Z die
Tabelle dieser Werte. Ihr additiver Anteil ist

    A(i,j) = Mittelwert Zeile i + Mittelwert Spalte j − Gesamtmittelwert.

Er erhält beide Randmittel. Der Rest Z − A hat zeilen- und spaltenweise
Mittelwert null. Wir prüfen diese Identitäten, die Zerlegung der
quadratischen Abweichung vom Gesamtmittel und das Verschwinden des
Restes für Unigramm und Bigramm bis auf Rundung.

Für die Vorhersagequalität zählen ausschließlich die 2.304 natürlichen
Kombinationen i = j. Wir vergleichen die NLL und die Top-1-Treffer mit
den beobachteten Logits und mit dem additiven Anteil. Den mittleren
Mehrverlust nach Entfernung der Wechselwirkung betrachten wir ab
0,02 Nats in jedem der drei Graphen als praktisch relevant. Wir
vergleichen zusätzlich die mittlere KL-Divergenz, die Änderung der
Spitzenentscheidung und den Anteil des Rests an der Gesamtvariation
über die 64 Kombinationen. Wir bewerten auch schädliche Interaktionen.

Die additive Zerlegung ist ein Diagnosewerkzeug, das Vergleichseingaben
voraussetzt. Sie wird nie für die Textgenerierung eingesetzt. Die
Zuordnung zur Vorgeschichte schließt auch Unterschiede in Häufigkeiten
und ungewöhnliche Wortfolgen der künstlichen Kombinationen ein. Das
Experiment erlaubt keine isolierte Zuschreibung an einen Zelltyp.
