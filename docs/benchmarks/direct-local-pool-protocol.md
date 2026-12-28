# Anzahl möglicher Quellen und Stärke des lokalen Folgereizes

Im [Transfertest](direct-local-transfer.md) wären nachträglich auf
Verben beschränkte Entscheidungen häufig richtig. Die reale Ausgabe
muss sämtliche 21 Wörter berücksichtigen. Wir behalten deshalb die
freie Entscheidung bei und untersuchen zwei mögliche Ursachen.

* Die 64 betrachteten inneren Zellen pro Empfänger könnten passende
  Quellen für die zeitliche Trennung übersehen. Wir vergleichen sie
  mit 128 und allen 214 inneren Zellen. Die Mengen sind pro Empfänger
  ineinander enthalten. Der Graph, 16 tatsächlich bildbare Kontakte
  pro Empfänger, Langzeitparameter und Inferenzbudget bleiben gleich.
  Die zusätzliche Suche betrifft das Training und wird mitgezählt.
* Die Kopplung der Kontaktregel an die volle Rezeptorantwort z könnte
  die relativ schwachen freien Antworten f übersteuern. Wir ändern in
  der zentrierten Kontaktregel z − f in c · z − f mit c aus
  {0,1, 0,25, 0,5, 1}. Ausgabeneuronen und alle anderen Parameter
  einschließlich der Korrektur ihres Mittelwerts bleiben beim Stand des
  Transfertests. Insbesondere bleibt dort a = 0,1. Die Einstellung
  c = 0,1 gleicht die beiden lokalen Zielgrößen an.

Entwicklung auf 15671 bis 15675 mit beiden Wörterbüchern je Graph.
Beobachtung nach 16, 64 und 256 Durchgängen mit identischen 24 Sätzen.
Auswahl nach Anzahl vollständiger Paare unter den acht zurückgehaltenen
Anfängen je Graph, dann Einzeltreffern, niedrigerer mittlerer Verb-NLL,
kleinerem Produkt aus Kandidatenzahl und Durchgängen, kleinerer
Kandidatenzahl und kleinerem c. Als Kostenmaß berichten wir die Zahl
lokaler Beobachtungen je Kontaktkandidat sowie Prozesswerte.

Bestätigung auf 15676 bis 15695. Wir kreuzen die gewählte Quellzahl und
Stärke mit 64 und 1 bei gleicher Übung und messen zusätzlich die alte
Referenz mit 256 Durchgängen. Für die gewählte Variante wiederholen
wir die [Eingriffe](direct-local-transfer-protocol.md) einschließlich
der vier Vertauschungen. Es gelten dieselben Kriterien. Zusätzlich
bezeichnen wir einen Vorteil zur alten Referenz erst ab 16 weiteren
vollständigen Paaren bei einem Gewinn auf wenigstens 14 von 20
Graphen als belastbar für dieses Protokoll.

Es gibt keine externe Entscheidungshilfe und keine Anpassung der
Temperatur in dieser Studie. Wir bewerten weiter deterministische
Generierung und berichten den Verlust separat.
