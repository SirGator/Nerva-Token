# Übertragung und Auswahl bei zwei gemeinsam notwendigen Hinweisen

Die [Diagnose](direct-local-carriers.md) fand keine einzelne trennende
Quelle unter 246 inneren Zellen. Wir variieren zunächst ausschließlich
bestehende Einstellungen. Gleiche fünf Ports je Richtung, Zellen,
Kontaktmöglichkeiten, Daten, Lernraten und Regeln wie im
[ersten Farbversuch](direct-local-switch-protocol.md).

## Erste Stufe

Auf 15766 bis 15775 messen wir vor jeder Bildung die innere Aktivität
vor dem letzten Tick der Anweisung für alle vier Eingaben. Die Antworten
werden erst in der Auswertung für die Wahl einer Gruppeneinstellung
benutzt. Die Lernregel selbst hat keine Kenntnis der vier Fälle.

* Anfangsbeträge der bestehenden E- und I-Verbindungen jeweils mit
  3, 7, 12 oder 17 multiplizieren. Alle ursprünglichen Beträge bleiben
  damit unter der bisherigen Grenze 1. Die neu gebildeten Kontakte
  starten weiterhin bei null.
* Gemeinsamer sigmoidaler Übertragungsfaktor mit den Paaren aus
  Grundwert und Steigung (0, 0,5), (0, 4), (−1, 8), (−2, 16) und
  (−4, 32). Die Quellaktivität x liefert x · sigmoid(b + kx).
* Dauer 2, 3, 4 oder 6 Ticks je Wort. Ein zusätzlicher Tick kostet
  einen vollständigen Netzschritt. Die zwei Ticks sind eine Kontrolle,
  bei der der zweite Hinweis erst begrenzt weit gelangen kann.

Je Quelle bestimmen wir den Abstand der Diagonalen zur Gegendiagonalen
in beiden Richtungen. Wir multiplizieren die vier Aktivitäten zuerst
mit dem Vorzeichen der Quelle. Sei D der kleinere der beiden größten
Abstände je Richtung auf einem Graphen. Positives D bedeutet, dass es
für jede der beiden Entscheidungen mindestens eine jeweils geeignete
Quelle gibt. Es wird keine dieser Quellen in das Netz eingesetzt.
Die Quellwahl bleibt der Lernregel überlassen.

Wir wählen nach der Anzahl der Graphen mit D > 0,01, dann Median von
D, mittlerer Anzahl trennender Quellen mit Abstand über 0,01, weniger
Ticks, kleinerer Summe der beiden Verstärkungen, dann kleinerer
E-Verstärkung und schließlich Reihenfolge der Übertragungsfunktionen.
Daneben werden drei isolierte Konfigurationen ausgewählt, bei denen
jeweils nur Verstärkungen, Übertragungsfunktion oder Ticks gegenüber
der Referenz frei sind. Die Referenz verwendet 3, 3, (0, 0,5), 3.

## Zweite Stufe

Auf den 20 neuen Graphen 15776 bis 15795 messen wir die innere
Trennbarkeit der fünf Einstellungen und trainieren jeweils beide
Zuordnungen über alle 256 Durchgänge. Identische Einstellungen laufen
jeweils nur einmal. Nur für die gemeinsam gewählte Einstellung
wiederholen wir sämtliche ursprünglichen Kontrollen. Wir verlangen
weiterhin mindestens 16 vollständig richtige Graphen und mindestens
zwölf mehr als bei zufälliger Quellwahl. Für den spezifischen Einfluss
der hemmenden Quellen bleiben 0,03 und 14 Siege die Mindestwerte.
Für eine robuste Verbesserung der inneren Trennbarkeit verlangen wir
D über 0,01 bei mindestens 16 von 20 neuen Graphen. Wir bewerten die
nutzbare Trennbarkeit und das tatsächliche Lernen unabhängig voneinander.
