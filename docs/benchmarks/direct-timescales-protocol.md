# Unterschiedliche Zeitskalen im direkten Netz

Im [Datenvergleich](direct-data-protocol.md) lernen die Geschichten
und die Bücher bei gleichem Startwert sehr unterschiedliche gemeinsame
Rückkopplungsstärken. Wir prüfen, ob einzeln gelernte Faktoren und
unterschiedliche Ausgangswerte die freie Satzqualität oder die
Vorhersage natürlicher Texte verbessern.

Für jede Zelle steht im Argument der tanh-Aktivierung der Term
`m_i · x_i` mit der vorigen Aktivität der Zelle. Die
Rückwärtsrechnung multipliziert den Gradienten durch diesen Pfad mit
`m_i`. Der Beitrag zum Gradienten des Faktors ist der Gradient vor der
Aktivierung mal `x_i`. Der vorhandene Mechanismus für zellbezogene
Offsets im Framework liefert die Werte im Vorwärtslauf. Diese
Koeffizienten sind frei trainierbar und können auch außerhalb des
Intervalls von null bis eins liegen. Sie bestimmen zusammen mit
Rückkopplung, Sättigung und Synapsenspuren die tatsächliche Dynamik.

## Vergleich vor dem Lauf

Die [ausgewählten Einstellungen](direct-data-protocol.md) pro Korpus,
2.048 Trainingsbeispiele, 90.112 Ziele in 1.024 Updates, 1.000 Zellen,
16.000 Kanten und vier Schritte pro Token bleiben gleich. Die drei
neuen Netzstarts sind 13701, 13702 und 13703. Wir betrachten in diesem
Versuch nur die bisherige Validierung. Die Optimierung der Zellfaktoren
benutzt die gleiche Lernrate und die gleiche komponentenweise Begrenzung
wie der geteilte Faktor. Bei einem geteilten Faktor summieren sich die
Gradienten aller Zellen vor der Begrenzung. Einzelne Zellgradienten
können daher deutlich kleiner sein.

| Profil | Eingabe und Ausgabe | Innen | Mittel zu Beginn |
|---|---:|---:|---:|
| shared | gemeinsam 0,3 | gemeinsam 0,3 | 0,3 |
| local | einzeln 0,3 | einzeln 0,3 | 0,3 |
| mid | einzeln 0,6 | einzeln 0,6 | 0,6 |
| mixed | gemischt | gemischt | 0,6 |
| fast-ports | 0,3 | 519 / 730 | 0,6 |
| slow-ports | 0,9 | 357 / 730 | 0,6 |

Bei mixed erhält je die Hälfte jeder Region 0,3 oder 0,9, bei ungerader
Größe eine Zelle 0,6. Die Zuordnung wird unabhängig von den Tokeninhalten
ausgelost. Die vier letzten Profile vergleichen gleich viele Parameter
und den gleichen mittleren Startwert. Der Vergleich shared gegen local
erfasst den Einfluss der getrennten Optimierung. Das Training verwendet
die normale Vorhersage des nächsten Tokens. Die Struktur bleibt fest.

Wir erfassen für Geschichten freie gültige Paare, korrekte Verbpaare
bei vorgegebenem Satz und die Zahl unterschiedlicher gültiger
Zwischensätze. Bei Büchern ist die mittlere NLL entscheidend. Ein
Profil ist ein Kandidat für einen unabhängigen Folgeversuch, wenn
es in allen drei Starts gegenüber shared bei Geschichten mindestens
gleich viele gültige Paare, insgesamt mindestens fünf zusätzliche
gültige Paare und mindestens 84 von 96 korrekten Verb-Paaren mit
Vorgabe erzielt oder bei Prosa in allen drei Starts die NLL senkt
und im Mittel mindestens 0,02 Nats gewinnt. Angaben zu verschiedenen
Zellgruppen und Streuungen beschreiben den Verlauf. Es gibt keine
Aussage darüber, wie lange eine konkrete Information im Netz bleibt.
