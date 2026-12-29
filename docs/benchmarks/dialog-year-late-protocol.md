# Wirkt die Schrittgrenze gezielter in der Feinabstimmung?

Im [ersten Versuch](dialog-year-drift.md) unterschieden sich
die beiden Anfangszustände schon in der Entwicklung stark. Beim
[früheren positiven Start](dialog-year-steps.md) ging dagegen
ein großer Teil der erlernten Fähigkeit erst kurz vor Ende verloren.

Wir vergleichen die [beiden unbegrenzten Rechnungen](dialog-year-slow.md)
auf Startgraph 16461 mit zwei Wiederholungen. Die ersten 2.640 Updates
bleiben frei. Für die folgenden 2.640 Updates gilt dieselbe Grenze
`D = 0,02` wie zuvor. Der Zeitpunkt folgt der tatsächlichen Phase des
Graphen. Die Rezeptoren, direkten Ausgänge, Beispiele, Reihenfolge
und übrigen Lernraten bleiben gleich. Für beide Wiederholungen müssen
die protokollierten Reihen bis einschließlich Schritt 2.640 bis auf
die Zeit mit der jeweiligen Referenz übereinstimmen.

Es gilt erneut das [vorab gewählte Kriterium](dialog-year-drift-protocol.md).
Beide letzten Stände sollen mindestens 150 von 220 unbekannten
Jahren bei `question` und mindestens 198 bei `end` erreichen.
Für einen Hinweis auf die Übertragung auf `long` müssen beide dort
mindestens 36 erreichen. Zusätzlich vergleichen wir den endgültigen
Verlust auf allen 17.600 Zielpositionen mit dem Mittel der letzten
330 Updates und zählen die vollständigen Trainingsantworten.

Die beiden Starts prüfen nur den Zeitpunkt des Eingriffs für
diese Aufgabe. Die Beispiele sind bereits wiederholt ausgewertete
Entwicklungsdaten. Unabhängige Texte bleiben getrennt.

~~~sh
for coupling in 0.75 -0.75
do
  python3 -B docs/benchmarks/tools/dialog_year_copy.py "/tmp/late-$coupling.json.gz" \
    --train "/tmp/late-$coupling" --seed 16461 --epochs 48 --device 0 \
    --slow-state 0.95 0.05 "$coupling" --fine-slow-drift 0.02
done
~~~
