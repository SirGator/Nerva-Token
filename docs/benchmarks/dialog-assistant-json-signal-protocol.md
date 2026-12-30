# Welche Entscheidung hilft bei JSON?

Im [Zeitversuch](dialog-assistant-timing-protocol.md) sind die ersten
Gesamtzahlen bekannt. Beim ursprünglichen Netz gelingen 20 von 96
neuen JSON-Aufgaben in vertrauten Sätzen, bei einem zusätzlichen
Takt 31 und bei zwei Takten 55. Mit zwei Takten gelingen 36 der
48 Arrays und 19 der 48 Objekte. Wir prüfen, wie stark die zuerst
gewählte öffnende Klammer die spätere Entscheidung beeinflusst.

## Zwei Formen, gleicher Inhalt

Beide Antworten müssen dieselben Angaben wiedergeben, etwa
`["Lina",1]` und `{"name":"Lina","nr":1}`. Nach der ersten Klammer
folgt in beiden Fällen ein Anführungszeichen. Erst **am dritten
Ausgabeschritt** unterscheiden sich die Ziele wieder. Im Array folgt
der Personenname, im Objekt der Feldname `name`.

Für jede der 96 Aufgaben behalten wir die Frage bei und geben dem
eingefrorenen Graphen entweder die zwei richtigen Antwortzeichen oder
die ersten beiden Zeichen der anderen Form vor. Wir beobachten die
freie Wahl an Position drei. Wir prüfen, dass sich bei den beiden
Verläufen bis dahin nur die öffnende Klammer als Eingabe ändert.
Wir zählen die von der Klammer abhängigen korrekten Wechsel
`Person → name` und `name → Person`. Die zweite Bedingung
widerspricht der Anweisung. Ein Wechsel belegt einen Einfluss der
eigenen Zeichen und ist für sich genommen kein Qualitätsziel.

Wir verwenden die vier Graphen `all`, `feedback1`, `feedback2` und
`prepare3` mit ihrer jeweiligen gelernten Taktung und zeigen auch die
96 Umformulierungen. Die freien Antworten werden getrennt nach
Abschluss, passender JSON-Struktur, Name und Zahl beurteilt.
Zusätzlich messen wir den ersten Fehler sowie an jeder Position
die Wahl mit bis dahin richtigem Anfang. Das trennt Folgefehler
von Schwierigkeiten bei der jeweiligen Position. Als strenge
Ausgabe gilt weiterhin ausschließlich das [gleiche Kriterium](dialog-assistant-transfer-protocol.md)
für die vollständige freie Antwort. Diese Nachuntersuchung eines
Startwertes ist explorativ.
