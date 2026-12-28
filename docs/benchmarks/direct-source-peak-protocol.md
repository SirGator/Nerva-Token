# Übertragung mit einem Maximum im Aktivitätsbereich des Buchmodells

Der [neutrale Versuch](https://github.com/SirGator/NERVA/blob/b203518/docs/research/local-amplitude.md)
nutzte die vorhandene Übertragung F(u) = u σ(b + g u) bei b = 2,
g = −0,5. Das Maximum liegt bei vier. Die direkten Buchnetze haben
tanh-Zellen und erreichen diese Aktivität nie. Für positive Aktivität
kann ein steilerer Abfall das Maximum in ihren Wertebereich legen.
Bei b = 2, g = −2,5 liegt es bei 0,8. Bei b = 0, g = −1,6 liegt es
nahe 0,8. Die Eingabezellen erhalten vier Schritte lang 0,9 von außen.
Negative Aktivitäten werden von einem negativen g stärker übertragen.
Die [frühere Reihe](direct-routing.md) verwendete nur g ≥ 0.

## Kontrollierte Übertragung

Wir ändern ausschließlich die beiden Parameter der vorhandenen
weichen Übertragung für alle Quellen. Die lokale plastische Spur
bleibt aktiv. Die direkte Bücherreferenz hat 135 Eingabe-, 256
innere und 135 Ausgabezellen und 32.000 Synapsen. Feste Topologie,
Profil loop, vier Schritte, Temperatur 0,02 und ein dreiphasiger
Durchgang über die acht [Trainingsbücher](direct-passes-protocol.md)
mit 16 Blöcken je Fenster. Keine lokale Neubildung in dieser
Kontrollreihe. Neuronale und synaptische Zustände entwickeln sich
über den ganzen Block ohne Neustart.

| Bias | Verstärkung |
|---|---|
| 0 | 0,5 (Referenz), 0, −0,5, −1,6, 1,6 |
| 2 | 0, −0,5, −2,5, 2,5 |

Drei Graphen 16426 bis 16428. Alle neun Varianten mit gleichen
Anfangsgewichten auf denselben 360.448 Zielen pro Graph. Die
abschließende mittlere Validierungs-NLL pro Token auf pg12, pg45
und pg36 wählt zwischen den vier negativen Einstellungen, bei
Gleichstand die frühere in Tabellenreihenfolge. Ein Gewinn muss
mindestens 0,02 Nats gegenüber der Referenz und gegenüber der
konstanten Übertragung beim selben Bias betragen, auf jedem Graphen
positiv sein und mindestens zwei der drei Bücher betreffen.
Vorzeichenumkehr bei gleichem Betrag dient, wo vorhanden, der Diagnose.

Nur bei Erreichen beider Kriterien wiederholen wir Kandidat,
Referenz und konstante Kontrolle auf fünf neuen Graphen 16429 bis
16433 und den vier [früheren Prüfbüchern](direct-passes.md). Diese
sind unabhängig von der Auswahl, aber im Projekt schon verwendet.
Die Bestätigung verlangt je Vergleich mindestens 0,02 Nats mit
Vorteil auf vier Graphen und drei Büchern. Wir berichten Top 1,
Verlauf, Zeit und Speicher auch bei verfehlten Kriterien. Auswahl
der Steigung durch lokales Lernen und Helligkeitsvariation sind
eigenständige Fragen.
