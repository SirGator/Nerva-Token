# Eingänge gruppieren, Rollen weiterhin lernen lassen

Nach dem [Anordnungsversuch](dialog-roles-order.md) vergleichen wir
vier Anfangsverdrahtungen. Die Referenz ist der direkte Dialoggraph.
Wir verändern nur die Ziele der 96 Synapsen von Rezeptoren zu
Kernzellen. Jeder der acht Rezeptoren hat zwölf verschiedene Ziele.
Identische Gewichte pro Rezeptor, 192 Verbindungen innerhalb des
Kerns, 96 zur Ausgabe und 16 Rückkopplungen bleiben bestehen.
Training, Startgraphen 16465–16469, `square`, 2.040 Updates und
Prüfungen entsprechen dem letzten Versuch.

* `original` reproduziert die Ausgangsbedingung.
* `even` verteilt den Eingang auf genau drei Rezeptoren pro Kernzelle.
* `aligned` legt nur die Anfangsverteilung der Eingänge fest. Sechs
  Buchstaben erreichen jeweils acht von 16 Inhaltszellen, beide
  Zahlen acht gemeinsame Auswahlzellen. Jeder der acht Eingänge
  erreicht zusätzlich vier von acht gemischten Zellen. Diese
  empfangen je drei Buchstaben und eine Zahl.
* `sham` tauscht für diese Anfangsverdrahtung die Plätze der zwei
  Zahlen mit zwei zufälligen Buchstaben. Alle Gruppengrößen und
  Grade bleiben erhalten. Die Tokenidentitäten, Gewichte je
  Rezeptor, Trainingslabels und Ausgabeneuronen bleiben unverändert.

Die Kernzellen werden je Graph zufällig den Gruppen zugeordnet. Die
Rekurrenz darf alle Grenzen kreuzen. Es gibt weder eine Unterteilung
nach erster und zweiter Position noch eine Weiterleitung zum
vorgegebenen Ziel. Die Gruppen gehen ausschließlich in die
Anfangsverdrahtung ein. Wir messen späte Auswahl, Erhalt der ersten
Aufgabe und Robustheit bei den bestehenden Eingriffen. Besonders
interessiert uns der gepaarte Unterschied `aligned` gegenüber `sham`
bei allen vier Entscheidungen je neuem Paar. Die fünf Startgraphen
dienen der Entwicklung. Ein Erfolg verlangt weiterhin mindestens
vier von sechs vollständige Paare in mindestens vier von fünf Graphen.
Eine eigenständige Prüfung mit anderen Startgraphen und anderen
Partnerschaften steht anschließend an.
