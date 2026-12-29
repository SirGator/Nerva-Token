# Die Wirkung gemeinsamer Parameterupdates begrenzen

Die [nachträglichen Eingriffe](dialog-year-intervention.md) in
den ersten Kopierversuch zeigen große Leistungsunterschiede, wenn
man drei gemeinsame Parameter auf frühere Werte setzt. Der nächste
Vergleich beginnt in beiden Fällen wieder beim ersten Lernschritt.

## Hypothese und Vorgehen

Die [Schranke für den langsamen Beitrag](https://github.com/SirGator/NERVA_Math/blob/fa3e172/docs/slow-drift.md)
könnte die Auswirkung einzelner abrupter Richtungsänderungen begrenzen.
Sie kontrolliert einen Beitrag beim gleichen Eingangsstrom. Eine
Verbesserung der Antworten des gesamten Netzes ist offen.

Wir prüfen `--slow-drift 0.02` in [beiden Ausgangslagen](dialog-year-slow.md)
mit Startwert 16461. Der erste Graph beginnt mit positiver, der zweite
mit negativer Kopplung. Alle 5.280 Lernschritte beider Graphen
verwenden dieselbe Begrenzung. Die übrigen Parameter, Daten,
Lernraten und Zeitpunkte der Strukturentwicklung bleiben gleich.
Neue Verbindungen können sich durch die geänderte Dynamik unterscheiden.
Die Schrittgrenze von 2 % des maximalen Strombetrags ist eine
experimentelle Wahl. Bei beiden Graphen dient der zuvor trainierte
Stand mit gleichem Startwert und gleicher Kopplung als Referenz.

Primär soll sich der **schlechtere** der beiden Endstände bei
`question` auf mindestens 150 von 220 unbekannten Zahlen verbessern.
Beide sollen bei `end` mindestens 198 erreichen. Als zusätzlicher
Hinweis auf Übertragung auf die lange Aufgabe müssen beide dort
mindestens 36 von 220 treffen. Es zählen alle Ziffern in richtiger
Reihenfolge und der Stopp. Wir berichten alle Rahmen mit den
[ursprünglichen Kriterien](dialog-year-slow-protocol.md) sowie
die Werte für die 880 bekannten Kontrollfragen.

Diese beiden Läufe testen die Abhängigkeit von der Initialisierung
der langsamen Zelle auf einem einzelnen Graphen und einer bekannten
Entwicklungsmenge. Ein übertragbarer Effekt benötigt unabhängige
Startgraphen und weitere Aufgaben.

~~~sh
for coupling in 0.75 -0.75
do
  python3 -B docs/benchmarks/tools/dialog_year_copy.py "/tmp/drift-$coupling.json.gz" \
    --train "/tmp/drift-$coupling" --seed 16461 --epochs 48 --device 0 \
    --slow-state 0.95 0.05 "$coupling" --slow-drift 0.02
done
~~~
