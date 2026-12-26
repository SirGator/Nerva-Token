# H70-H · Zusatzfrage zur Wahl der beiden Ausgangsgraphen

Die [Hauptstudie](h70-multigraph-protocol.md) vergleicht eine einzelne
Zweiergruppe aus G mit der erweiterten Gruppe aus zehn Initialisierungen.
Nach dem Ergebnis auf den zehn Validierungsgraphen ergänzen wir eine
explorative Kontrolle. Könnte die ursprüngliche Zweiergruppe ungewöhnlich
schlecht abschneiden?

* Aus der festgelegten Reihenfolge der zehn Suchgraphen bilden wir
  fünf disjunkte Paare (881, 883), (1201, 1202), (1203, 1204),
  (1205, 1206) und (1207, 1208).
* Für jedes Paar führen wir die vollständige Suche aus G mit 31
  Bewertungen durch. Wir übernehmen einzelne NLL-Werte aus dem
  H-Suchprotokoll nur bei identischem Graphen und identischen Parametern.
  Abweichende Kandidaten werden separat berechnet. Das erste Paar muss
  die Kandidaten, die NLL und die Auswahl aus G exakt reproduzieren.
* Wir vergleichen die eingefrorenen fünf Ergebnisse auf denselben zehn
  Validierungsgraphen 1301 bis 1310 mit OpenRead und Multi. Berichtet
  werden die mittlere NLL und die Zahl der Initialisierungen mit
  niedrigerer NLL als OpenRead. Die erste Regel muss Pair aus der
  Hauptvalidierung exakt treffen.

Diese Zusatzanalyse verwendet keine Abschlussdaten. Sie ändert weder
die eingefrorenen Parameter noch die Kriterien der Hauptstudie.
Da die Zehnergruppe alle fünf Paare umfasst, erlaubt der Vergleich
keine allgemeine Aussage über die erforderliche Anzahl an Graphen.
