# Welche Lernziele helfen bei den acht Fällen?

Den [Zweiertest](direct-binding-micro.md) wiederholen wir mit der längeren Trainingsdauer der ersten Bindungsversuche auf der kurzen Fassung. Alle Arme verwenden genau dieselben vier kurzen Sätze je Update, dieselben acht Zeilen im Wechsel und dieselben 25 Zielpositionen. Die Reihenfolge ist kausal. Für den ersten Laut kann die zweite Antwort nur über die Anpassung gemeinsamer Parameter beim Training relevant sein.

| Arm | Erster Laut | Zweiter Laut | Alle übrigen Positionen |
|---|---:|---:|---:|
| single | 8 | 0 | 0 |
| verbs | 8 | 8 | 0 |
| prefix | 8 | 0 | 1 |
| full | 8 | 8 | 1 |

Die Gewichtssumme dient jeweils der Normierung. Das Kürzel prefix bezeichnet die ganze Sequenz einschließlich der Wörter nach dem zweiten Laut, nur das Ziel zweiter Laut erhält Gewicht null. Alle 109 Ausgabeneuronen bleiben im Softmax.

Drei Netzwerkstarts 14701–14703, identische 1.000 Zellen, 16.000 Kanten, drei interne Schritte und je 1.536 Updates. Lernratenwechsel bei 768 und 1.152. Hauptmaß sind Läufe mit acht strikten Treffern beim ersten Laut, danach die Gesamtzahl dieser Treffer, dann mittlere negative Log-Wahrscheinlichkeit. Ziel für das Fortsetzen dieses Aufbaus ist vollständige Anpassung in mindestens zwei von drei Läufen. Die sechs Zwischentokens und das deaktivierte Spurenschreiben dienen als nachgelagerte Diagnosen. Der Versuch enthält nur Trainingspaare. Eine Übertragung auf fremde Kombinationen bleibt davon getrennt.
