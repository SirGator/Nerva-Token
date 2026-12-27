# Wie lange sollte eine Ortsfolge gleich bleiben?

Die [216 Durchgänge](direct-binding-practice.md) deuten darauf hin, dass längere getrennte Übungen bei identischen Beispielen helfen. Wir prüfen, wie sich die Dauer des zusammenhängenden Abschnitts und der erste Ort auswirken. Alle weiteren Einstellungen aus der [Übungsstudie](direct-binding-practice-protocol.md) einschließlich Datenteilung und lokaler Dynamik bleiben bestehen.

Wir verdoppeln auf 432 Durchgänge mit 12.096 Updates zu zwölf Beispielen und je 25 Zielen. Die ersten 216 Durchgänge liegen in der Entwicklung, die nächsten 108 in der Stabilisierung und die letzten 108 im Fine-Tuning. Die letzten beiden Phasen enthalten in allen Bedingungen dieselben gemischten Beispiele in exakt derselben Reihenfolge.

* **mixed** mischt durchgehend.
* **gate27, gate54 und gate108** zeigen in der Entwicklung jeweils 27, 54 oder 108 Durchgänge dieselbe Ortsreihenfolge und wechseln danach. Das Tor kommt im ersten Abschnitt zuerst.
* **brook27, brook54 und brook108** sind die Spiegelbilder dazu.

Jeder der 336 Trainingssätze kommt in jedem Lauf genau 432-mal vor. Die Position und Identität jedes Zielverbs ist für jedes einzelne Beispiel aller Varianten gleich. Bei gate54 bleibt der erste Teil bis Update 3.024 identisch mit der bisherigen blocks-Folge. Wir prüfen dies am Trainingsverlust.

Für die erste Auswahl verwenden wir den bisherigen Start 14701. Wir sortieren nach vollständigen Fragepaaren für unbekannte Kombinationen, dann vollständigen Einzelantworten, zuletzt nach aufsteigender Verb-NLL. Erreicht der beste Lauf mindestens 34/48 Fragepaare, wiederholen wir ihn und mixed unter 14702 und 14703. Nur wenn die ausgewählte Folge bei jedem der drei Starts die Grenze erreicht, öffnen wir für beide Bedingungen die zwölf zusätzlichen Testkombinationen mit denselben Satzformen. Auf dem Test verlangen wir erneut mindestens 34/48 vollständige Paare pro Start. Ein Vorteil durch die Reihenfolge erfordert zusätzlich im Mittel mindestens fünf weitere Paare und einen Vorsprung auf jedem Start. Bekannte Paare, ausgeschaltete Spuren und längere Zwischensätze dienen der Diagnose.
