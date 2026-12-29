# Welche positiven Reize sollen die Partner erreichen?

Beim [gekreuzten Quellenvergleich](direct-local-positive-protocol.md)
gilt für jede Zelle mit Aktivität x die Übertragung x σ(0,5 x),
sofern der logistische Faktor die erste darstellbare Zahl oberhalb
von 0,5 erreicht. Dies wirkt bei kleinen Aktivitäten annähernd wie
eine Halbierung der positiven Anteile. Wir prüfen, wie Stärke und
Sperre auf den gleichen lokalen Schaltkreisen zusammenwirken.

## Auswahl

Wir entwickeln auf den neuen Graphen 16429 bis 16431 die Partner
einmalig wie im Quellenvergleich. Danach lernen alle Kandidaten mit
denselben anfänglich gewichtslosen Verbindungen, gleichen vier
Rechenschritten, gleichen 16.384 Textblöcken und gleicher Aufteilung
zwischen lokaler Bildung und gemeinsamem Training. Kurzzeitige
synaptische Veränderungen bleiben aktiv. Wir ändern nur die beiden
festen Einstellungen der schon vorhandenen Quellenübertragung

    F(x) = x σ(g x) wenn σ(g x) ≥ c, sonst 0.

* g liegt bei 0,125, 0,5, 1,25 oder 2.
* Für die nominelle Schwelle t wählen wir 0, 0,008, 0,032 und 0,125.
  c ist die auf FP32 gerundete Zahl σ(g t). Bei t = 0 verwenden
  wir wie bisher die nächstgrößere FP32-Zahl über 0,5.
* Referenz ist g = 0,5 mit t = 0. Es gibt keine Änderung durch
  die Wahl einer besonders erfolgreichen Zwischenstufe.

Maßgeblich ist nach 1.024 Fenstern der mittlere Sprachverlust
auf pg12, pg45 und pg36. Wir berichten alle 16 Verläufe und
die Trefferzahlen. Die Variante mit der kleinsten mittleren NLL
wird bei mindestens 0,01 Nats Vorteil und positivem Saldo bei
allen drei Graphen auf acht weiteren Graphen 16432 bis 16439
gegen die Referenz geprüft. Bei Gleichstand wählen wir zuerst
das kleinere t, dann das kleinere g. Die Auswertung auf den vier
bereits bekannten Prüfbüchern des Quellenvergleichs erfordert
0,01 Nats Gewinn und die gleiche Richtung auf mindestens sechs
Graphen und drei Büchern. Die Prüfung kontrolliert die Reproduzierbarkeit
über Graphen. Unbekannte natürliche Sprachdomänen und andere
Vokabulare bleiben offen.

Die Schwelle verändert Signalstärke, Aktivitätsverteilung und
Lernverlauf gemeinsam. Eine höhere Schwelle kann die nötige
Aktivierung abschneiden. Bei t größer null hat F eine Sprungstelle.
Die Gradienten gelten im jeweils aktiven Zweig. Es gibt keine
neue Ausgabematrix und keine zusätzliche Zellfunktion.
