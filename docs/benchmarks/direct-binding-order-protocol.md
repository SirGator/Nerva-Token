# Welche Reihenfolge überfordert die Ortsbindung?

Die erste richtige Antwort hängt davon ab, ob der zuerst genannte Ort auch zuerst erfragt wird. Wir variieren, welche dieser Abhängigkeiten das Netz während der Entwicklung üben muss. Alle Varianten behalten dieselben zwölf Tiere, beide Positionen für jedes Tier, dieselben 42 Trainingskombinationen und dieselben ersten und zweiten Ziellaute in **jedem** Update.

Ausgangspunkt ist die [kurze, zufällig gemischte Folge](direct-binding-batches-protocol.md) mit 1.512 Updates, zwölf Beispielen je Update, 25 Zielen je Beispiel, drei Schritten je Eingabe und Netzwerkstart 14701. Der erste und zweite Laut erhalten Gewicht acht. Wir wählen für einzelne Schritte eine andere vorhandene Trainingszeile desselben Tierpaares, deren beide Laute identisch sind.

| Bedingung | Beschränkung | Verbleibende Unterscheidung |
|---|---|---|
| scene | Zuerst wird das Tor beschrieben | Erfragter Ort wechselt |
| query | Zuerst wird das Tor erfragt | Reihenfolge der Ortsbeschreibungen wechselt |
| first | Zuerst beschriebenes Tier antwortet zuerst | Beide Orte wechseln, gleiche zeitliche Reihenfolge |
| last | Zuletzt beschriebenes Tier antwortet zuerst | Beide Orte wechseln, umgekehrte zeitliche Reihenfolge |

Pro Bedingung wird einmal über alle Updates eingeschränkt und einmal nur über die ersten 756 Updates. Dann folgen im zweiten Fall alle unveränderten Zeilen des Referenzlaufs. In jedem vollständigen eingeschränkten Durchgang kommen 168 verschiedene Beispiele je zweimal vor. Das halbiert die Vielfalt und erhält die Anzahl der Eingaben. Die Beschränkung wirkt nur auf Trainingsdaten.

Wir werten bei allen Läufen sämtliche 336 Trainings- und 96 Validierungszeilen frei aus. Diagnostisch vergleichen wir bei durchgehender Beschränkung die zugehörigen 48 Validierungszeilen mit den 48 komplementären. Bei mindestens 43 von 48 **vollständigen** Antworten für beide Bedingungen first und last, aber unter 34 von 48 vollständigen Fragepaaren in der Referenz, gilt die variable Abfragereihenfolge als beobachtete zusätzliche Hürde. Eine einzelne solche Aufgabenerleichterung ist kein Beleg für die Ursache.

Primäres Transfermaß der vier Lernfolgen mit zweiter, vollständiger Hälfte sind ganze Fragepaare auf der Validierung, gefolgt von Einzelfortsetzungen und kleinerer Verb-NLL. Ab 34 von 48 vollständigen Fragepaaren erfolgt eine Wiederholung mit 14702 und 14703. Bis zum Erreichen dieser Schwelle in allen drei Läufen bleibt der getrennte Test geschlossen. Jede erste oder zweite Antwort entsteht aus dem fortlaufenden neuronalen Zustand. Der Auswerter hat keinen Einfluss auf die Generierung.
