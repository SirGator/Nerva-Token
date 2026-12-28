# Bleibt die gelernte Wechselwirkung in einem laufenden Strom wirksam?

[Die 20 erfolgreichen Graphen](direct-local-maturation.md) arbeiteten
jeweils ab Ruhe. Jetzt prüfen wir 20 neue Graphen 15842 bis 15861.
Unveränderte Parameter mit der übertragenen Quelle, Abstand 32,
1.024 Durchgängen und zwei entgegengesetzten Zuordnungen. Training
weiter auf einzelnen Folgen. Die Kombination zweier Folgen wird
ausschließlich geprüft.

## Messung

Jedes der 16 geordneten Paare der vier Eingaben wird auf einer frischen
Kopie geprüft. Nach dem ersten Farbreiz und der ersten Anweisung
entscheidet der eindeutige Gewinner aller fünf Zellen über die Antwort
und dann über den folgenden Punkt. Beide werden als normale Eingaben
zurückgeführt. Die nächste Farbe und Anweisung treffen auf diesen
Zustand. Wieder werden zwei Tokens frei erzeugt. Ein Gleichstand
beendet die Probe als Fehler. Kein erzwungener Punkt, keine Korrektur.
Primär müssen alle vier erzeugten Tokens stimmen. Wir geben zusätzlich
die zweite Antwort unabhängig vom ersten Erfolg an.

* Hauptbedingung ohne Unterbrechung. Zum Vergleich ein Neustart nach
  dem ersten Satz wie im bisherigen Einzelversuch.
* Pause von einem, sechs, 24 oder 96 Ticks ohne Reiz. Alle Zustände
  und die lokale Dynamik laufen weiter.
* Eingriffe direkt nach dem ersten Punkt. Nur die synaptischen Spuren
  löschen oder die Zellaktivität einschließlich der lokalen
  Freisetzungshistorie bei erhaltenen Spuren zurücksetzen. Beide
  sind diagnostische Eingriffe. Als weitere Kontrolle werden die
  kurzfristigen Schreibvorgänge für die gesamte Paarfolge gesperrt.
* Die Diagnose verwendet bei allen Varianten denselben trainierten
  Graphen. Kein Ergebnis ändert Verbindungen oder Parameter.

Für eine erfolgreiche Übertragung verlangen wir mindestens 16 von 20
Graphen mit sämtlichen 16 Paaren und beiden Zuordnungen ohne
Unterbrechung. Der Verlust gegenüber dem Neustart darf höchstens
32 der 640 Paarentscheidungen betragen. Einen Hinweis auf eine
wesentliche Ursache werten wir ab mindestens 64 durch den jeweiligen
Eingriff zusätzlich richtigen Paaren und 14 gewonnenen Graphen.
Zusätzlich werden Wiederholungen und Änderungen getrennt gezählt.
