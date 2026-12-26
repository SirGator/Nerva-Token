# H75–H81 · Pilot zum Training der lokalen Dynamik

Die eingefrorenen Medium-Modelle wurden mit einem Rechteckreiz und
Beobachtung nach zwei Schritten trainiert. Kürzere und überlappende
Reize aus dem [Hauptversuch](h75-protocol.md) können die Eingaben
aus dem während des Trainings gesehenen Bereich verschieben.

Wir prüfen als **explorative Ergänzung** eine endliche, überwachte
Optimierung für die Armschemata B und C. Pro Modell trainieren wir
vier Koeffizienten der lokalen synaptischen Regel und die zeitliche
Verteilung des Eingangsreizes bei fester Fläche. Die Zahl der Parameter
hängt weder von der Textlänge noch von der Anzahl der Synapsen ab.

- Eingaben sind die ersten 384 Tokens von PG514. Die ersten 256 dienen
  als Vorlauf. Danach minimieren wir den mittleren Verlust der nächsten
  128 Tokenvorhersagen. PG514 wurde bereits in H70-D verwendet.
- Für B bleibt die Skala 1. Für C kalibrieren wir die Skala einmal
  mit Vorlauf wie in der [Zusatzkontrolle](h75-matched-protocol.md)
  auf demselben Trainingsfenster. Sie bleibt im weiteren Verlauf fest.
- Die Startwerte sind $[-5,8,-12,0]$ für die lokale Regel und $u=0$
  für den Reiz $[1+u,1-u]$. Pro Durchlauf versuchen wir für jede der
  fünf Koordinaten beide Richtungen. Wir behalten den besten Kandidaten
  mit strikt kleinerem Trainingsverlust. Schrittweiten im ersten Durchlauf
  sind $[0{,}5,2,2,2,0{,}05]$, im zweiten die Hälfte. Beide Varianten haben
  damit 21 Auswertungen einschließlich der Ausgangslage. Bei jedem Versuch
  läuft die ganze Trajektorie mit der geänderten Regel neu.
- Wir bewerten Start und Ergebnis auf den 16 bekannten Passagen von
  PG55 und PG16 mit der bisherigen Aufteilung und ohne Nachjustierung.
  Die Testwerte aus dem Hauptversuch waren bei der Konzeption bekannt.
  Das ist kein neuer unabhängiger Sprachtest. Das Sprachkriterium bleibt
  0,01 Nats Verbesserung in jeder Modell-Buch-Kombination bei maximal
  10 % Abweichung der Schreibmenge.

Dieses Training erfasst die Wirkung der geänderten Reize und synaptischen
Dynamik bis zur Ausgabe. Es baut keinen Gradientenverlauf über die
Textlänge auf. Es lässt Grundgewichte, Embeddings und Sprachkopf fest.
