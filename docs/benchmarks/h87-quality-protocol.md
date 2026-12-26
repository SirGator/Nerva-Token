# H87 · Transfer bei wachsendem Fast-Netz

Explorativer Größenvergleich auf der [H86-Aufgabe](h86-protocol.md).
Vor der Auswertung legen wir 256, 1.000 und 10.000 Neuronen sowie die
ersten drei H86-Initialisierungen 12201–12203 fest. Die Qualitätsmessung
behält alle 48 Trainingsgeschichten und alle 24 Balanced-Testgeschichten
bei. 50.000 Neuronen wären bei identischem Design eine zusätzliche Stufe,
sofern die gemessene Laufzeit in das Budget passt.

| Neuronen | Eingabebreite | Auslesemerkmale | Kanten |
|---:|---:|---:|---:|
| 256 | 65 | 256 | 4.096 |
| 1.000 | 251 | 1.000 | 16.000 |
| 10.000 | 2.501 | 10.000 | 160.000 |
| 50.000 | 12.501 | 50.000 | 800.000 |

Wie in H86 bleibt der Fast-Graph mit vier Schichten, Grad 16, vier
Schritten je Token und passiver Prognose fest. Die Eingabeskala beträgt
0,9 je Koordinate. Eingabeenergie, Kapazität des Kopfes, Netzstruktur
und Rechenkosten ändern sich gemeinsam. Ein gleicher Seed paart die
Versuche, erzeugt über Größen hinweg aber unterschiedliche Embeddings.

Pro Seed wird jedes Tier-Jahreszeit-Paar einmal ausgelassen. Trainingslängen
0, 16 und 64 sowie die Gewichtung Reweighted entsprechen H86. Jede Auslese
verwendet 3.395 aktive Zeilen mit Gesamtgewicht 8.148. Mittelwerte und
Standardabweichungen entstehen ausschließlich aus den gewichteten
Trainingszeilen des jeweiligen Durchlaufs. Auch bei breiten Netzen
erhalten wir die Ridge-Strafe von $10^{-5}$ und den freien Achsenabschnitt.

Für standardisierte Aktivitäten $Z$, Diagonalmatrix $D$ der Zeilengewichte,
Gesamtgewicht $n$ und Indikatorziele $Y$ sei $X=\sqrt D Z$ und
$T=\sqrt D(Y-\bar Y)$. Die duale Lösung
$W=X^\top (XX^\top+n\lambda I)^{-1}T$ benötigt eine quadratische Matrix
der Zeilenzahl. Die primale Lösung verwendet
$(X^\top X+n\lambda I)^{-1}X^\top T$. Wir vergleichen beide Verfahren
numerisch und prüfen bei 256 Neuronen alle erzeugten Folgen gegen H86.

Die Auslese sieht im Test ausschließlich die aktuellen Aktivitäten.
Die sieben Tokens werden frei mit Rückführung des jeweils gewählten
Tokens erzeugt. Primär zählen die vollständigen Treffer nach 64
Zwischentokens unter 144 Fällen pro Seed. Zusätzlich berichten wir die
beiden Verben und die gepaarten Differenzen gegen 256 Neuronen. Bei nur
drei Seeds erfolgt keine Bewertung nach der Acht-von-zehn-Regel aus H86.

## Zusätzliche Kontrollen nach dem Pilotlauf

Nach den vollständigen Treffern bei 1.000 und 10.000 Neuronen prüfen wir
zwei Erklärungen für den Deckeneffekt. Beide Kontrollen sind explorativ.

1. Wir ergänzen bei 1.000 Neuronen alle sieben weiteren H86-Initialisierungen
   12204–12210. Als Vergleich dienen die bereits vorliegenden H86-Folgen
   mit 256 Neuronen für genau dieselben Seeds und Geschichten.
2. Für die drei ursprünglichen Seeds begrenzen wir bei 1.000 und 10.000
   Neuronen die Auslese auf 256 Merkmale. Aus jeder der vier Schichten
   verwenden wir vor Training und Generierung feste 65, 64, 63 und 64
   Ausgänge. Die Auswahl erfolgt wie in H86 nach Intervallmitten. Bei
   Schichtbreite $m$ und $k$ Merkmalen sind die lokalen Indizes
   $\lfloor (2i+1)m/(2k)\rfloor$ für $0≤i<k$. Die Trainingsantworten
   stammen aus denselben Graphen. Rückgeführte Tokens werden neu erzeugt.
   Die Eingabebreite und die Amplitude pro Koordinate bleiben unverändert.
