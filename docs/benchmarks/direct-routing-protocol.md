# Welche Rolle spielt die Krümmung der Signalübertragung?

Bei den [gekreuzten Vorgeschichten](direct-interaction.md) kommt die
Ausgabe einer Summe aus zwei Einzelwirkungen sehr nahe. Wie viel davon
hängt an der Übertragung jedes einzelnen Quellsignals?

Das Framework kennt die feste Kennlinie

\[
f_{b,g}(x) = x\,\sigma(b + g x),\qquad
\sigma(z) = 1/(1+\exp(-z)).
\]

Bei g = 0 ist die Kennlinie linear. Ein von Null verschiedener Wert
kann bereits aus der Addition zweier Reize an einer Quelle eine
gemeinsame Wirkung am nächsten Ziel erzeugen. Das sagt noch nichts
über die Stärke, Richtung oder Brauchbarkeit der resultierenden
Ausgabe nach mehreren Schritten. Auch mit g = 0 bleiben tanh und
lokale synaptische Spuren aktiv.

## Messplan

Auf einem festen Graphen mit 526 Zellen, 32.000 Synapsen und je
135 festen Ein- und Ausgängen testen wir alle zwölf Kombinationen
von b ∈ {0, −1} und g ∈ {0, 0,5, 2, 8, 32, 128}. Die Referenz ist
b = 0 und g = 0,5. Bei gleichem b haben alle sechs Varianten dieselbe
Steigung am Ursprung. Bei großen Aktivitäten ändert sich auch die
Signalstärke. Die Versuche können die Krümmung und die weitergeleitete
Signalmenge folglich nur nahe null auseinanderhalten.

Die Parameter gelten für alle Quellen. Die übertragenen Beiträge
entstehen weiterhin aus ihrer Aktivität, den gerichteten Synapsen
und deren Kurzzeitzustand. Die zwei gemeinsamen Parameter sind in
allen drei Phasen und im Betrieb eingefroren. Lernbar bleiben die
Gewichte, der gemeinsame rekurrente Faktor und die Zellbiaswerte
wie in der [Bücherstudie](direct-library.md). Für alle Varianten
verwenden wir vier Schritte, Temperatur 0,02 und die ursprüngliche
Reizstärke. Auf der CPU laufen 4.096 Updates mit je vier gemischten
Blöcken aus denselben acht Trainingsbüchern mit insgesamt 360.448
Zielen. Start ist 14841. Wir messen Trainingsdauer, Prozessspeicher
und die Größe der eingefrorenen Modelle.

## Bewertung

Wir sortieren die Alternativen nach geringstem mittlerem Verlust
auf pg12, pg45 und pg36, dann mehr Treffern, kleinerem g und zuletzt
geringerem Betrag von b. Die beste Alternative und die Referenz
vergleichen wir auch auf den gekreuzten Vorgeschichten mit und ohne
synaptische Schreibvorgänge. Ab 0,02 Nats Gewinn folgen drei weitere
Graphen 14842 bis 14844. Der Vorteil muss bei allen drei positiv
und im Mittel erneut mindestens 0,02 Nats groß sein. Für den
gesonderten Nachweis nützlicher Wechselwirkung verlangen wir auf
jedem dieser drei Graphen mindestens 0,02 Nats Vorteil gegenüber
der eigenen additiven Näherung. Die Buchtests bleiben hiervon getrennt.
