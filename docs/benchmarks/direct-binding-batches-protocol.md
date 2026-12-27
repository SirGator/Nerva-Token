# Wirkt die Zusammensetzung eines Updates auf die Ortsbindung?

Bei zwei Tieren enthält jedes Update beide möglichen Laute gleich oft. Bei vier und zwölf Tieren zeigt die bisherige Folge ganze Updates zu einem einzelnen Paar. Wir prüfen, wie sich die Verteilung der Lernsignale innerhalb eines Updates auf die Ausgaben auswirkt. Die [Aufgabe mit fester Satzform](direct-binding-load-protocol.md), Zellzahl, Lernraten und direkte Ausgabe bleiben gleich.

Pro Bedingung verwenden wir ein Update mit so vielen Zeilen wie Tieren. Bei vier Tieren gibt es vier Zeilen, bei zwölf Tieren zwölf. Innerhalb einer Größe und Länge sind alle vier Arme exakt budgetgleich. Sie erhalten jeden einzelnen Trainingssatz in jeder Runde einmal. Bei 1.512 Updates entspricht das 126 bzw. 54 ganzen Durchgängen. Die Vergleiche zwischen den Größen haben unterschiedliche Kosten. Die drei Phasen wechseln nach 756 und 1.134 Updates.

* **grouped** mischt ganze Gruppen zu je acht Szenen eines Tierpaares und schneidet die Folge in Batches.
* **random** mischt alle Zeilen.
* **paired** mischt die Szenen, hält dabei beide Fragerichtungen derselben Szene zusammen.
* **balanced** ordnet die bekannten Tierpaare in vollständige Paarungen. Die zwei Fragen bleiben zusammen. Jedes Tier liefert genau einmal den ersten und einmal den zweiten gefragten Laut pro Update. Nur das Training nutzt diese Anordnung.

Jeder Vergleich enthält die kurze und die lange Satzform als getrennte Trainingsaufgaben. Netzwerkstart 14701 und Datenstart 14700. Alle 16 Läufe sind explorativ. Das Hauptmaß bei vier Tieren sind vollständige freie Fragepaare auf den sechs bekannten Kombinationen. Bei zwölf Tieren zählt es auf den zwölf neuen Validierungskombinationen. Danach entscheiden exakte Einzelfortsetzungen und die Verb-NLL. Bei mindestens 34 von 48 unbekannten Paaren prüfen wir die gewählte Kombination aus Reihenfolge und Länge erneut mit den Netzwerkstarts 14702 und 14703. Die Testkombinationen bleiben bis zur Erfüllung derselben Schwelle auf allen drei Starts geschlossen.
