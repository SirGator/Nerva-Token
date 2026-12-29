# Wiederholung der Rollenwahl mit anderen Paaren und Startgraphen

Zehn neue Startgraphen 16470–16479. Die Trainingsliste wird einmal
mit der Permutation `ABCDEF → AFDCEB` umbenannt. Die Zahlen behalten
ihre Positionen. Damit sind die neuen Prüfpaare AB, BD, DF, FE, EC
und CA vollständig verschieden von den bisherigen. Jedes Modell
wird von Grund auf trainiert. Auch die Umkehrungen fehlen im Training.
Ergebnisse zu diesen Paaren in früheren Modellen sind bekannt.

Wir wiederholen die drei [Gruppierungen der Beispiele](dialog-roles-order.md)
mit ursprünglicher Verdrahtung, ferner die drei weiteren
[Eingangsprojektionen](dialog-roles-regions.md) mit `square`.
Alle sechs Varianten verwenden je Start dieselben 2.040 Updates,
24.480 Ziele, 72.000 Eingaben und 216.000 neuronalen Schritte.

Primär zählt die Zahl vollständiger neuer Paare nach 2.040 Updates.
Für den Vorteil der gemeinsamen Vierergruppen über `mixed` verlangen
wir mindestens acht von zehn Startgraphen mit strikt mehr gelösten
Paaren und insgesamt mindestens zwölf zusätzlich gelöste Paare
von 60. Dieselben Kriterien gelten separat für den Vorteil von
`aligned` über `sham`. Das absolute Ziel bleibt bei mindestens vier
von sechs vollständigen Paaren in mindestens acht der zehn Graphen.
Zusätzlich berichten wir die Einzelantworten, die erste Aufgabe,
den Einfluss einer Pause und den Beitrag der schnellen Spuren.
