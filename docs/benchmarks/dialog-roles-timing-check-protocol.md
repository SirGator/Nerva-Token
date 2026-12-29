# Prüfung der gewählten Reizdauer

Der [Entwicklungsvergleich](dialog-roles-timing.md) wählt vier
Schritte pro Reiz und den anfänglichen Gedächtniskoeffizienten
0,3. Wir prüfen diese Wahl auf neuen Graphen 16480–16489.
Jeder Graph erhält seine eigene Umbenennung der Buchstaben. Dazu
sortieren wir sie nach dem SHA-256-Wert des ASCII-Texts
`nerva-roles-check/{seed}/{letter}`. Die ersten sechs Zeichen der
Trainingsliste werden gemäß der resultierenden Reihenfolge abgebildet.
Die sechs zurückgehaltenen ungeordneten Paare bilden wieder einen
Kreis. Die Modelle werden unabhängig trainiert, die Aufteilung wechselt
pro Startgraph. Dieselben Buchstaben können in anderen Modellen in
Trainings- oder Testpaaren vorkommen.

* Vier Einstellungen für die Interaktion. Drei und vier Schritte
  jeweils mit 0,65 und 0,3. Nur der anfängliche Koeffizient der
  Kernzellen ändert sich. Die Randzellen starten immer bei 0,3.
* Die gewählte Einstellung zusätzlich ohne Zell-Gate, ohne
  schnelle Schreibregel und ohne beide, jeweils neu trainiert.
* Alle mit festem anfänglichem Graphen ohne Eingangsgruppen,
  48 Zellen, 400 Synapsen, 2.040 Updates in Vierergruppen.
  Bei drei bzw. vier Schritten entspricht dies 216.000 bzw.
  288.000 neuronalen Schritten pro Lauf.

Für einen replizierten Vorteil gegenüber drei Schritten mit 0,65
verlangen wir in acht von zehn Starts strikt mehr vollständige neue
Paare und insgesamt mindestens zwölf zusätzliche von 60.
Das absolute Ziel bleibt in acht von zehn Graphen mindestens vier
von sechs. Alle übrigen Vergleiche sind diagnostisch. Ergebnisse
für die eingeübten Antworten sowie die erste Stelle ohne Zahl und
die zeitlichen Unterbrechungen bleiben getrennt.
