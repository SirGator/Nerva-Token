# Wirkt die Nachfrage in Abhängigkeit von beiden Ortsangaben?

Eine Netzantwort kann sich mit der Nachfrage ändern, etwa durch eine
stabile Präferenz für einen Tierlaut bei „Tor“. Für eine Bindung von
Tier und Ort muss sich diese Wirkung umkehren, wenn man ausschließlich
die beiden Orte der Vorstellung vertauscht. Wir prüfen diese Bedingung
an den vier eingefrorenen [Periodenmodellen](direct-binding-period.md)
des Starts 14701 auf der Validierung.

## Vier Versionen je Szene

Zu den 96 tatsächlichen Fragepaaren erzeugen wir je zwei weitere
Präfixe, indem wir die beiden ersten Ortswörter vertauschen. Die
Reihenfolge der Tiere, die Verben der Vorstellung und der Zwischensatz
bleiben dabei erhalten. In jeder der vier Varianten messen wir die
erste freie Entscheidung aus allen 109 Zellen. Es gibt keine Maske
und keine Kombination mehrerer Ausgaben zur Generierung.

Sei a der Laut des Tieres am ursprünglichen Tor und b der Laut des
Tieres am ursprünglichen Bach. D ist der Unterschied der beiden
Logits a minus b. Die Zeilen 0 und 1 entsprechen der ursprünglichen
und der vertauschten Ortsangabe. T und B bezeichnen die Nachfrage.

\[
J = (D_{0,T} - D_{0,B}) - (D_{1,T} - D_{1,B}).
\]

Ein strikt richtiges Maximum bei allen vier Entscheidungen setzt
J > 0 voraus. Eine bloße Vorliebe für einen Ort oder eine feste
Wahl nach dem ersten oder zweiten Tier fällt aus J heraus. Positive
Werte allein reichen nicht für richtige Ausgaben. Wir messen J und
seine Beträge, den Einfluss der Nachfrage auf den gesamten zentrierten
Logitvektor und die tatsächlichen Entscheidungen. Die vier Versionen
einer Szene sind voneinander abhängig.

## Getrennte Eingriffe

Wir setzen vor dem Wort „Vom“ der ersten Nachfrage entweder nur die
synaptischen Spuren, nur die Zellen einschließlich lokaler
Freigabedetektoren oder beides auf den Anfangszustand zurück.
Der physische Schrittzähler bleibt erhalten. Der letzte Fall muss für
jede feste Nachfrage unabhängig von der früheren Zuordnung dasselbe
Ergebnis erzeugen. Bei gelöschten Spuren können erhaltene Zellen neue
Spuren bilden. Das unterscheidet den Versuch von der bisherigen
Deaktivierung über die gesamte Sequenz.

Alle unveränderten ersten Entscheidungen müssen exakt mit den
gespeicherten Fortsetzungen übereinstimmen. Wir veröffentlichen
Diagnosewerte ohne Auswahl oder Test auf weiteren Tierpaaren.

[Messwerte zu den vier Eingriffen](direct-binding-square.md)
